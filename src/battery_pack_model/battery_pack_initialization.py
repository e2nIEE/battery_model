"""
Initialization of a battery pack.
"""

from collections.abc import Mapping
from math import ceil, isfinite

from battery_model.battery_parameters import BatteryParameters
from battery_model.solver_parameters import SolverParameters
from .battery_pack import BatteryPack
from .battery_pack_input import BatteryPackInput
from .battery_pack_parameters import BatteryPackParameters


def calculate_battery_pack_parameters(
    energy: float,
    nominal_voltage: float,
    params: BatteryParameters,
) -> BatteryPackParameters:
    """
    Calculates series-parallel configuration for a battery pack.
    The number of series-connected batteries approximates the target nominal voltage.
    The number of parallel strings is rounded up to meet or exceed the target nominal energy.

    Parameters
    ----------
    energy:
        Target nominal battery pack energy.
    nominal_voltage:
        Target nominal battery pack voltage.
    params:
        Battery parameters (including nominal voltage and nominal capacity).

    Returns
    -------
    BatteryPackParameters:
        Calculated series-parallel configuration.

    Raises
    ------
    ValueError:
        If target battery pack energy, voltage, or battery parameters are invalid.
    """

    values = {
        "energy": energy,
        "nominal_voltage": nominal_voltage,
        "battery nominal voltage": params.nominal_voltage,
        "battery nominal capacity": params.nominal_capacity,
    }

    for name, value in values.items():
        if not isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and > 0.")

    num_batteries_series = max(1, round(nominal_voltage / params.nominal_voltage))
    energy_per_parallel_string = num_batteries_series * params.nominal_voltage * params.nominal_capacity
    num_batteries_parallel = ceil(energy / energy_per_parallel_string)

    return BatteryPackParameters(
        num_batteries_series=num_batteries_series,
        num_batteries_parallel=num_batteries_parallel,
    )


def initialize_battery_packs(
    inputs: Mapping[int, BatteryPackInput],
    params: BatteryParameters,
    solver: SolverParameters,
    initial_time: float = 0.0,
) -> dict[int, BatteryPack]:
    """
    Initializes battery packs from validated input data.
    Storage elements with in_service=False are skipped.

    Parameters
    ----------
    inputs:
        Validated battery-pack inputs keyed by pandapower storage index.
    params:
        Battery parameters.
    solver:
        Solver parameters.
    initial_time:
        Initial battery pack simulation time (default: 0.0).

    Returns
    -------
    dict[int, BatteryPack]:
        Initialized battery packs keyed by storage index.

    Raises
    ------
    ValueError:
        If initial time is invalid or an input mapping key does not match its BatteryPackInput.storage_index.
    """

    if not isfinite(initial_time) or initial_time < 0.0:
        raise ValueError("initial_time must be finite and >= 0.")

    battery_packs: dict[int, BatteryPack] = {}

    for storage_index, data in inputs.items():
        if storage_index != data.storage_index:
            raise ValueError(f"Input key {storage_index} does not match data.storage_index {data.storage_index}.")

        battery_pack_params = calculate_battery_pack_parameters(
            energy=data.max_energy,
            nominal_voltage=data.nominal_voltage,
            params=params,
        )

        battery_packs[storage_index] = BatteryPack(
            params=params,
            solver=solver,
            battery_pack_params=battery_pack_params,
            max_energy=data.max_energy,
            min_energy=data.min_energy,
            initial_time=initial_time,
            initial_soc=data.initial_soc,
            ambient_temperature=data.ambient_temperature,
            initial_temperature=data.initial_temperature,
        )

    return battery_packs