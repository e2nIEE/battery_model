"""
Coupling of battery-pack simulations to pandapower networks.

Provides classes and functions for initializing battery packs from pandapower storage elements and simulating their
operation using active-power setpoints.
"""

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import replace
import logging

logger = logging.getLogger(__name__)

from math import isfinite
from numbers import Real
import numpy as np
import pandapower as pp
import pandas as pd
from pathlib import Path
import weakref

from battery_model.battery_parameters import BatteryParameters
from battery_model.solver_parameters import SolverParameters, create_absolute_tolerances
from .battery_pack import BatteryPackStepResult
from .battery_pack_config import battery_pack_configs
from .battery_pack_initialization import initialize_battery_packs
from .battery_pack_input import BatteryPackInput, read_battery_pack_inputs
from .battery_pack_paths import RESULTS_PACK_DIR


TIME_STEP = 15 * 60  # 15 min


class BatteryPackCoupling:
    """
    Definition of battery-pack initialization and simulation for pandapower.

    Battery packs are initialized from the net.storage elements and their corresponding configurations.
    The class maintains the internal battery states across simulation steps and updates the associated storage elements
    in the pandapower network.
    """

    def __init__(
        self,
        net: pp.pandapowerNet,
        params: BatteryParameters,
        solver: SolverParameters,
        configs: Mapping[int, Mapping],
        time_step: float = TIME_STEP,
        initial_time: float = 0.0,
        run_power_flow: bool = False,
    ) -> None:
        """
        Initializes the battery-pack coupling with parameters from net.storage and battery_pack_config.py.
        Furthermore, initializes initial time and the time step.

        Parameters
        ----------
        net:
            pandapower net.
        params:
            Battery parameters.
        solver:
            Solver parameters.
        configs:
            Battery pack configs.
        time_step:
            Battery pack simulation time step (default: TIME_STEP = 900 s (15 minutes)).
        initial_time:
            Initial battery pack simulation time (default: 0.0).
        run_power_flow:
            If 'True', runs power flow simulation.

        Raises
        ------
        ValueError:
            If time_step is not finite and positive or initial_time is not
            finite and non-negative.
        """

        if not np.isfinite(time_step) or time_step <= 0.0:
            raise ValueError("time_step must be finite and > 0.")

        if not np.isfinite(initial_time) or initial_time < 0.0:
            raise ValueError("initial_time must be finite and >= 0.")

        self._net_ref = weakref.ref(net)
        self.time_step = time_step
        self.current_time = initial_time
        self.run_power_flow = run_power_flow
        self.inputs: dict[int, BatteryPackInput] = read_battery_pack_inputs(
            net=net,
            configs=configs,
        )

        if "remaining_capacity" not in self.net.storage.columns:
            self.net.storage["remaining_capacity"] = float("nan")

        self.battery_packs = initialize_battery_packs(
            inputs=self.inputs,
            params=params,
            solver=solver,
            initial_time=initial_time,
        )

    @property
    def net(self) -> pp.pandapowerNet:
        """
        Returns the associated pandapower network.
        """

        net = self._net_ref()

        if net is None:
            raise RuntimeError("The pandapower network no longer exists.")

        return net


    def simulate_step_with_results(
        self,
        power_setpoints: Mapping[int, float] | None = None,
    ) -> dict[int, BatteryPackStepResult]:
        """
        Simulates one time step for all battery packs.
        If no power setpoints are provided, the current active-power values are read from net.storage.p_mw.
        External power limits and battery-state-dependent limits are applied. The resulting actual power,
        state-of-charge and remaining capacity are written back to the corresponding storage elements.

        Parameters
        ----------
        power_setpoints:
            Requested active power keyed by pandapower storage index.
            If None, the values are read from net.storage.p_mw.

        Returns
        -------
        dict[int, BatteryPackStepResult]:
            Dictionary with battery pack simulation results keyed by pandapower storage index.

        Raises
        ------
        ValueError:
            If storage indices are invalid, setpoints are missing for active storage elements, or power values are not
            finite numbers.
        RuntimeError:
            If the associated pandapower network no longer exists.
        """

        if power_setpoints is not None:
            unknown_indices = set(power_setpoints) - set(self.battery_packs)
            if unknown_indices:
                raise ValueError(f"No battery pack initialized for storage indices: {sorted(unknown_indices)}")

            active_indices = {
                index
                for index, battery_input in self.inputs.items()
                if battery_input.in_service
            }

            missing_indices = active_indices - set(power_setpoints)

            if missing_indices:
                raise ValueError(f"Missing power setpoints for active storage indices: {sorted(missing_indices)}")
        else:
            power_setpoints = {
                storage_index: self.net.storage.at[storage_index, "p_mw"] * 1e6
                for storage_index in self.battery_packs
            }

        for storage_index, power in power_setpoints.items():
            if isinstance(power, bool) or not isinstance(power, Real) or not isfinite(power):
                raise ValueError(f"Power setpoint for storage {storage_index} must be a finite number.")

        self.current_time += self.time_step

        results = {}

        for storage_index, battery_pack in self.battery_packs.items():
            if not self.inputs[storage_index].in_service:
                continue

            requested_power = power_setpoints[storage_index]

            battery_input = self.inputs[storage_index]

            min_power = (
                battery_input.min_power
                if battery_input.min_power is not None
                else float("-inf")
            )
            max_power = (
                battery_input.max_power
                if battery_input.max_power is not None
                else float("inf")
            )

            # Warn if power is limited
            limited_by_min = requested_power < min_power
            limited_by_max = requested_power > max_power

            limited_power = max(min_power, min(requested_power, max_power))
            externally_limited = limited_by_min or limited_by_max

            power_limit_reasons = []

            if limited_by_min:
                power_limit_reasons.append("min_power")

            if limited_by_max:
                power_limit_reasons.append("max_power")

            result = battery_pack.step(time=self.current_time, power=limited_power)

            power_limit_reasons.extend(result.power_limit_reasons)

            result = replace(
                result,
                requested_power=requested_power,
                externally_power_limited=externally_limited,
                power_limit_reasons=tuple(power_limit_reasons),
            )

            if externally_limited or result.state_power_limited:
                logger.warning(
                    f"Storage {storage_index}: Requested power could not be reached.\n"
                    f"  Requested power: {requested_power:.2f} W\n"
                    f"  Actual power:    {result.actual_power:.2f} W\n"
                    f"  Limit reasons:   {', '.join(result.power_limit_reasons)}"
                )

            self.net.storage.at[storage_index, "p_mw"] = result.actual_power / 1e6
            self.net.storage.at[storage_index, "soc_percent"] = result.soc * 100.0
            self.net.storage.at[storage_index, "remaining_capacity"] = result.battery_pack_remaining_capacity

            results[storage_index] = result

        if self.run_power_flow:
            pp.runpp(self.net)

        return results


    def simulate_profile_with_results(
        self,
        power_profiles: Mapping[int, Sequence[float]],
    ) -> list[dict[int, BatteryPackStepResult]]:
        """
        Simulates multiple time steps using predefined power profiles.
        Each profile contains active-power setpoints keyed by pandapower storage index. All profiles must have the same
        non-zero length. Each time step is simulated sequentially, retaining the internal battery states between steps.

        Parameters
        ----------
        power_profiles:
            Requested active-power profiles keyed by pandapower storage index.
            Each sequence contains one setpoint per simulation time step.

        Returns
        -------
        list[dict[int, BatteryPackStepResult]]:
            List of dictionaries with battery pack simulation results for each time step.
            Each dictionary contains the results keyed by pandapower storage index.

        Raises
        ------
        ValueError:
            If storage indices are invalid, profiles are missing for active storage elements, profile lengths differ,
            profiles are empty, or power values are not finite numbers.
        """

        unknown_indices = set(power_profiles) - set(self.battery_packs)

        if unknown_indices:
            raise ValueError(f"No battery pack initialized for storage indices: {sorted(unknown_indices)}")

        active_indices = {
            index
            for index, battery_input in self.inputs.items()
            if battery_input.in_service
        }

        missing_indices = active_indices - set(power_profiles)

        if missing_indices:
            raise ValueError(f"Missing power profiles for active storage indices: {sorted(missing_indices)}")

        if not power_profiles:
            raise ValueError("No power profiles provided.")

        num_steps = len(next(iter(power_profiles.values()), ()))

        if num_steps == 0:
            raise ValueError("Power profiles must not be empty.")

        if any(len(profile) != num_steps for profile in power_profiles.values()):
            raise ValueError("All power profiles must have the same length.")

        for storage_index, profile in power_profiles.items():
            value: float
            for value in profile:
                if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not isfinite(value):
                    raise ValueError(f"Invalid power value for storage index {storage_index}: "
                                     f"invalid type {type(value).__name__}.")

        results: list[dict[int, BatteryPackStepResult]] = []

        for step_index in range(num_steps):
            setpoints = {storage_index: profile[step_index] for storage_index, profile in power_profiles.items()}
            results.append(self.simulate_step_with_results(setpoints))

        return results


class StorageSimulator:
    """
    Provides a simplified interface for battery-pack simulations.

    Initializes battery and solver parameters and delegates simulation to BatteryPackCoupling.
    The internal battery states are retained between successive simulation calls.
    """

    def __init__(
        self,
        net: pp.pandapowerNet,
        configs: Mapping[int, Mapping],
        time_step: float = TIME_STEP,
    ) -> None:
        """
        Initializes the storage simulator.

        Parameters
        ----------
        net:
            pandapower net.
        configs:
            Battery-pack configs.
        time_step:
            Battery pack simulation time step (default: TIME_STEP = 900 s (15 minutes)).

        Raises
        ------
        ValueError:
            If time_step is not finite and positive.
        """

        if not np.isfinite(time_step) or time_step <= 0.0:
            raise ValueError("time_step must be finite and > 0.")

        self._net_ref = weakref.ref(net)
        self.time_step = time_step

        params = BatteryParameters()
        solver = SolverParameters(absolute_tolerances=create_absolute_tolerances(params.num_sei_segments))

        self.coupling = BatteryPackCoupling(
            net=self.net,
            params=params,
            solver=solver,
            configs=configs,
            time_step=time_step,
            initial_time=0.0,
            run_power_flow=False,
        )

    @property
    def net(self) -> pp.pandapowerNet:
        """
        Returns the associated pandapower network.
        """

        net = self._net_ref()

        if net is None:
            raise RuntimeError("The pandapower network no longer exists.")

        return net


    def simulate_step(
        self,
        power_setpoints: Mapping[int, float] | None = None,
    ) -> pp.pandapowerNet:
        """
        Simulates one time step and updates the pandapower network.

        Parameters
        ----------
        power_setpoints:
            Requested active power keyed by pandapower storage index.
            If None, the values are read from net.storage.p_mw.

        Returns
        -------
        pandapowerNet:
            Updated pandapower net.
        """

        self.coupling.simulate_step_with_results(power_setpoints=power_setpoints)

        return self.net


    def simulate_profile(
        self,
        power_profiles: Mapping[int, Sequence[float]],
    ) -> pp.pandapowerNet:
        """
        Simulates a complete power profile and updates the pandapower network.

        Parameters
        ----------
        power_profiles:
            Requested active-power profiles keyed by pandapower storage index.

        Returns
        -------
        pandapowerNet:
            Updated pandapower net after all profile time steps have been simulated.
        """

        self.coupling.simulate_profile_with_results(power_profiles=power_profiles)

        return self.net


_SIMULATORS: dict[
    int,
    tuple[weakref.ReferenceType, StorageSimulator],
] = {}


def _get_or_create_simulator(
    net: pp.pandapowerNet,
    time_step: float | None = None,
) -> StorageSimulator:
    """
    Returns the simulator associated with a net or create a new one.
    An existing simulator is reused to preserve battery states between successive calls. A new simulator is initialized
    with the configured battery-pack parameters if no simulator exists for the net.

    Parameters
    ----------
    net:
        pandapower net.
    time_step:
        Battery pack simulation time step.
        If None, TIME_STEP = 900 s (15 minutes) is used when creating a new simulator. An existing simulator retains its
        original time step.

    Returns
    -------
    StorageSimulator:
        Existing or newly initialized storage simulator.

    Raises
    ------
    ValueError:
        If a different time step is requested for an existing simulator.
    """

    net_id = id(net)
    entry = _SIMULATORS.get(net_id)

    if entry is not None:
        net_ref, simulator = entry

        if net_ref() is net:
            if time_step is not None and simulator.time_step != time_step:
                raise ValueError("time_step cannot be changed during an active simulation.")

            return simulator

    if time_step is None:
        time_step = TIME_STEP

    simulator = StorageSimulator(
        net=net,
        configs=battery_pack_configs,
        time_step=time_step,
    )

    def remove_simulator(ref: weakref.ReferenceType) -> None:
        current = _SIMULATORS.get(net_id)

        if current is not None and current[0] is ref:
            del _SIMULATORS[net_id]

    net_ref = weakref.ref(net, remove_simulator)
    _SIMULATORS[net_id] = (net_ref, simulator)

    return simulator


def simulate_storage_from_net(
    net: pp.pandapowerNet,
    time_step: float | None = None,
) -> pp.pandapowerNet:
    """
    Simulates one time step using the power setpoints in a pandapower net.
    The simulator is initialized automatically on the first call and reused for subsequent calls with the same network.
    This preserves the internal battery states between simulation steps.
    The active-power setpoints are read from net.storage.p_mw. The resulting actual power is written back to the net.

    Parameters
    ----------
    net:
        pandapower net.
    time_step:
        Battery pack simulation time step (default: TIME_STEP = 900 s (15 minutes)).
        The time step cannot be changed during an active simulation.

    Returns
    -------
    pandapowerNet:
        Updated pandapower net.
    """

    simulator = _get_or_create_simulator(net=net, time_step=time_step)
    simulator.simulate_step()

    return net


def simulate_storage_from_excel(
    net: pp.pandapowerNet,
    excel_path: str | Path,
    *,
    time_step: float = TIME_STEP,
    sheet_name: str | int = 0,
    output_filename: str = "battery_pack_results.xlsx",
) -> pp.pandapowerNet:
    """
    Simulates storage power profiles from an Excel file on a copied network.
    The first column identifies the time steps. The remaining column headers must correspond to integer indices in
    net.storage. Each row contains the active-power setpoint for one simulation interval.

    The time-step labels are not used to determine the simulation intervals. All rows are processed in their original
    order. The first simulation step ends at t=time_step, and subsequent steps are separated by the same interval.
    Positive power denotes charging; negative power denotes discharging.

    Each storage element must have a corresponding entry in battery_pack_configs and must be in service. Battery states,
    including temperature and aging, are retained between successive time steps.

    The original network remains unchanged. The returned copy contains the final actual active power, state-of-charge
    and remaining capacity for each simulated storage element. No power flow is performed.

    The internal battery states are not retained between separate calls to this function.

    Parameters
    ----------
    net:
        pandapower net (not modified).
    excel_path:
        Path to the Excel file containing power profiles.
    time_step:
        Battery pack simulation time step (default: TIME_STEP = 900 s (15 minutes)).
    sheet_name:
        Name or index of the Excel worksheet (default: first sheet).
    output_filename:
        File name for results Excel file (default: battery_pack_results.xlsx).

    Returns
    -------
    pandapowerNet:
        Deep copy of input net with updated storage results.

    Raises
    ------
    ValueError:
        If the Excel file contains invalid power profiles, storage indices, missing configurations or storage elements
        that are not in service. Also raised if time_step is not finite and positive.
    """

    if not np.isfinite(time_step) or time_step <= 0.0:
        raise ValueError("time_step must be finite and > 0.")

    profile = pd.read_excel(excel_path, sheet_name=sheet_name, header=0, index_col=0, engine="openpyxl")

    if len(profile.index) == 0:
        raise ValueError("Excel power profile must contain at least one time step.")

    if len(profile.columns) == 0:
        raise ValueError("Excel power profile must contain at least one storage column.")

    powers_by_storage = {}

    for column in profile.columns:
        if isinstance(column, (bool, np.bool_)) or not (
            isinstance(column, (int, np.integer))
            or isinstance(column, str) and column.isascii() and column.isdecimal()
        ):
            raise ValueError(
                f"Storage column header must be a non-negative integer. "
                f"Invalid type: {type(column).__name__}."
            )
        storage_index = int(column)

        if storage_index < 0:
            raise ValueError(
                f"Storage column header must be a non-negative integer. "
                f"Invalid type: {type(column).__name__}."
            )

        if storage_index in powers_by_storage:
            raise ValueError(f"Duplicate storage column for index {storage_index}.")

        if storage_index not in net.storage.index:
            raise ValueError(f"Storage index {storage_index} does not exist in net.storage.")

        if storage_index not in battery_pack_configs:
            raise ValueError(f"No configuration for storage {storage_index} in battery_pack_configs.")

        selected = profile[column]

        if selected.map(lambda value: isinstance(value, (bool, np.bool_))).any():
            raise ValueError(
                f"Power column must contain numeric MW values, not booleans. "
                f"Column type: {type(column).__name__}."
            )
        try:
            powers_mw = pd.to_numeric(selected, errors="raise").to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Power column must contain numeric MW values. "
                f"Column type: {type(column).__name__}."
            ) from exc

        powers_w = powers_mw * 1e6

        if not np.isfinite(powers_w).all():
            raise ValueError(
                f"Power column contains missing or non-finite power values. "
                f"Column type: {type(column).__name__}."
            )

        powers_by_storage[storage_index] = powers_w

    updated_net = deepcopy(net)

    simulator = StorageSimulator(
        net=updated_net,
        configs={index: battery_pack_configs[index] for index in powers_by_storage},
        time_step=time_step,
    )

    for storage_index in powers_by_storage:
        if not simulator.coupling.inputs[storage_index].in_service:
            raise ValueError(f"Storage {storage_index} is not in service.")

    results = simulator.coupling.simulate_profile_with_results(power_profiles=powers_by_storage)

    rows = []

    for step_index, step_results in enumerate(results, start=1):
        for storage_index, result in step_results.items():
            rows.append({
                "Time step": step_index,
                "Storage index": storage_index,
                "SOC / %": result.soc * 100.0,
                "Remaining capacity / Ah": result.battery_pack_remaining_capacity,
                "Requested power / MW": result.requested_power / 1e6,
                "Actual power / MW": result.actual_power / 1e6,
                "Limit reasons": ", ".join(result.power_limit_reasons),
            })

    results_df = pd.DataFrame(rows)

    output_path = RESULTS_PACK_DIR / output_filename
    output_path.parent.mkdir(parents=True, exist_ok=True)

    results_df.to_excel(
        output_path,
        index=False,
        engine="openpyxl",
    )

    return updated_net