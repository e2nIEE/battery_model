"""
Simulation interface for battery pack model.
"""

from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)

import numpy as np
from scipy.integrate import solve_ivp

from battery_model.battery import battery_rhs, calculate_battery_current_from_power, calculate_battery_electrical_state
from battery_model.battery_parameters import BatteryParameters
from battery_model.circuit import calculate_remaining_capacity
from battery_model.reset_events import ResetEvent, collect_reset_events
from battery_model.solver_parameters import SolverParameters
from battery_model.state import BatteryState, create_initial_state
from battery_model.utils import get_state_constraints, reset_state_to_boundary
from .battery_pack_parameters import BatteryPackParameters


@dataclass(slots=True)
class BatteryPackStepResult:
    """
    Stores results of battery pack simulation step.

    Parameters
    ----------
    time:
        End time of battery pack simulation step.
    requested_power:
        Requested battery pack power (positive for charging and negative for discharging).
    actual_power:
        Calculated battery pack power.
    battery_pack_voltage:
        Battery pack voltage.
    battery_pack_current:
        Battery pack current.
    soc:
        State of charge.
    battery_pack_remaining_capacity:
        Battery pack remaining capacity.
    temperature:
        Battery temperature.
    externally_power_limited:
        If 'True', power limited due to max/min_power.
    state_power_limited:
        If 'True', power limited due to battery state.
    power_limit_reasons:
        Reason for power limitation ('min_power', 'max_power', 'soc_limit',
        'charge_power_limit', 'discharge_power_limit').
    """

    time: float
    requested_power: float
    actual_power: float
    battery_pack_voltage: float
    battery_pack_current: float
    soc: float
    battery_pack_remaining_capacity: float
    temperature: float
    externally_power_limited: bool
    state_power_limited: bool
    power_limit_reasons: tuple[str, ...]


class BatteryPack:
    def __init__(
        self,
        params: BatteryParameters,
        solver: SolverParameters,
        battery_pack_params: BatteryPackParameters,
        max_energy: float,
        min_energy: float | None,
        initial_time: float,
        initial_soc: float,
        ambient_temperature: float,
        initial_temperature: float | None = None,
    ) -> None:
        """
        Initializes a battery pack and its initial state.

        Parameters
        ----------
        params:
           Battery parameters.
        solver:
            Solver parameters.
        battery_pack_params:
            Series-parallel configuration of battery pack.
        max_energy:
            Maximum stored energy in battery pack.
        min_energy:
            Minimum permitted stored energy in battery pack.
        initial_time:
            Initial battery pack simulation time.
        initial_soc:
            Initial state of charge.
        ambient_temperature:
            Ambient temperature.
        initial_temperature:
            Initial battery temperature (default: ambient_temperature if 'None').

        Raises
        ------
        ValueError:
            If parameters are invalid.
        """

        if not np.isfinite(max_energy) or max_energy <= 0.0:
            raise ValueError("max_energy must be finite and > 0.")

        if min_energy is None:
            min_energy = 0.0

        if not np.isfinite(min_energy) or not 0.0 <= min_energy < max_energy:
            raise ValueError("min_energy must satisfy 0 <= min_energy < max_energy.")

        if not np.isfinite(initial_time) or initial_time < 0.0:
            raise ValueError("initial_time must be finite and >= 0.")

        if not np.isfinite(initial_soc) or not 0.0 <= initial_soc <= 1.0:
            raise ValueError("initial_soc must be finite and between 0.0 and 1.0.")

        if initial_soc * max_energy < min_energy:
            raise ValueError("Initial energy is below min_energy.")

        if not np.isfinite(ambient_temperature) or ambient_temperature <= 0.0:
            raise ValueError("ambient_temperature must be finite and > 0.")

        if initial_temperature is None:
            initial_temperature = ambient_temperature
        elif not np.isfinite(initial_temperature) or initial_temperature <= 0.0:
            raise ValueError("initial_temperature must be finite and > 0.")

        self.params = params
        self.solver = solver
        self.battery_pack_params = battery_pack_params
        self.max_energy = max_energy
        self.min_energy = min_energy
        self.time = initial_time
        self.ambient_temperature = ambient_temperature
        self.state = create_initial_state(
            initial_soc=initial_soc,
            initial_temperature=initial_temperature,
            params=params,
        )
        self.reset_events: list[ResetEvent] = []


    def step(
        self,
        time: float,
        power: float,
    ) -> BatteryPackStepResult:
        """
        Advances battery pack model to a specified time.
        The requested power is assumed constant over the integration interval.
        Positive power means charging; negative power means discharging.

        Parameters
        ----------
        time:
            End time of battery pack simulation step interval (must be greater than current simulation time).
        power:
            Requested battery pack power.

        Returns
        -------
        BatteryPackStepResult:
            Calculated battery pack power, voltage, current, state of charge, remaining capacity, temperature,
            and power-mismatch indicator.

        Raises
        ------
        ValueError:
            If time or power is invalid.
        RuntimeError:
            If numerical integration fails.
        """

        if not np.isfinite(time) or time <= self.time:
            raise ValueError("New time must be finite and greater than previous time.")

        if not np.isfinite(power):
            raise ValueError("power must be finite.")


        dt = time - self.time

        def rhs(
            t: float,
            current_state_vector: np.ndarray,
        ) -> np.ndarray:
            return battery_rhs(
                time=t,
                state_vector=current_state_vector,
                current_profile=None,
                ambient_temperature=self.ambient_temperature,
                params=self.params,
                power=power,
                num_batteries_series=self.battery_pack_params.num_batteries_series,
                num_batteries_parallel=self.battery_pack_params.num_batteries_parallel,
            )

        max_step = min(self.solver.maximum_step, dt)
        first_step = self.solver.first_step

        if first_step is not None:
            first_step = min(first_step, max_step)

        solution = solve_ivp(
            fun=rhs,
            t_span=(self.time, time),
            y0=self.state.to_array(),
            method=self.solver.method,
            t_eval=[time],
            rtol=self.solver.relative_tolerance,
            atol=self.solver.absolute_tolerances,
            first_step=first_step,
            max_step=max_step,
            dense_output=True,
        )

        if not solution.success or solution.y.shape[1] == 0:
            raise RuntimeError(f"Battery integration failed at t={time}: {solution.message}")

        reset_events = collect_reset_events(
            solution=solution,
            params=self.params,
            power=power,
            num_batteries_series=self.battery_pack_params.num_batteries_series,
            num_batteries_parallel=self.battery_pack_params.num_batteries_parallel,
        )

        state_vector = reset_state_to_boundary(
            state_vector=solution.y[:, -1],
            state_constraints=get_state_constraints(self.params),
            num_sei_segments=self.params.num_sei_segments,
        )

        self.state = BatteryState.from_array(
            state_vector=state_vector,
            num_sei_segments=self.params.num_sei_segments,
        )
        self.time = time
        self.reset_events.extend(reset_events)

        # Calculate battery quantities
        battery_current, power_limit_reasons = calculate_battery_current_from_power(
            power=power,
            state=self.state,
            params=self.params,
            num_batteries_series=self.battery_pack_params.num_batteries_series,
            num_batteries_parallel=self.battery_pack_params.num_batteries_parallel,
        )

        battery_voltage, _ = calculate_battery_electrical_state(
            current=battery_current,
            state=self.state,
            params=self.params,
        )

        battery_remaining_capacity = calculate_remaining_capacity(
            self.state,
            self.params,
        )

        # Calculate battery pack quantities
        battery_pack_voltage = self.battery_pack_params.num_batteries_series * battery_voltage
        battery_pack_current = self.battery_pack_params.num_batteries_parallel * battery_current
        battery_pack_remaining_capacity = self.battery_pack_params.num_batteries_parallel * battery_remaining_capacity

        actual_power = battery_pack_voltage * battery_pack_current
        state_power_limited = bool(power_limit_reasons)

        return BatteryPackStepResult(
            time=time,
            requested_power=power,
            actual_power=actual_power,
            battery_pack_voltage=battery_pack_voltage,
            battery_pack_current=battery_pack_current,
            soc=self.state.soc,
            battery_pack_remaining_capacity=battery_pack_remaining_capacity,
            temperature=self.state.temperature,
            externally_power_limited=False,
            state_power_limited=state_power_limited,
            power_limit_reasons=power_limit_reasons,
        )