"""
Thermal battery model.
"""

from .battery_parameters import BatteryParameters
from .state import BatteryState
from .utils import arrhenius_resistance_factor


def calculate_temperature_derivative(
    dissipated_power: float,
    ambient_temperature: float,
    state: BatteryState,
    params: BatteryParameters,
) -> float:
    """
    Calculates temperature derivative.

    Parameters
    ----------
    dissipated_power:
        Dissipated power.
    ambient_temperature:
        Ambient temperature.
    state:
        Battery state.
    params:
        Battery parameters.

    Returns
    -------
    float:
        Temperature time derivative.
    """

    return ((dissipated_power - params.thermal_conductance * (state.temperature - ambient_temperature))
            / params.heat_capacity)


def calculate_dissipated_power(
    current: float,
    state: BatteryState,
    internal_resistance: float,
    r1: float,
    r2: float,
    r3: float,
) -> float:
    """
    Calculates dissipated power.

    Parameters
    ----------
    current:
        Battery current.
    state:
        Battery state.
    internal_resistance:
        Internal resistance.
    r1:
        RC resistance 1.
    r2:
        RC resistance 2.
    r3:
        RC resistance 3.

    Returns
    -------
    float:
        Dissipated power.
    """

    return (internal_resistance * current**2 + state.rc_voltage_1**2 / r1 + state.rc_voltage_2**2 / r2
            + state.rc_voltage_3**2 / r3)


def calculate_internal_resistance(
    state: BatteryState,
    params: BatteryParameters,
) -> float:
    """
    Calculates internal resistance.

    Parameters
    ----------
    state:
        Battery state.
    params:
        Battery parameters.

    Returns
    -------
    float:
        Battery internal resistance.
    """

    resistance = (params.std_internal_resistance *
                  (1.0 + params.resistance_factor * state.capacity_loss / params.nominal_capacity))

    resistance *= arrhenius_resistance_factor(
        activation_energy=params.activation_energy_internal_resistance,
        temperature=state.temperature,
        reference_temperature=params.reference_temperature,
        gas_constant=params.gas_constant,
    )

    return params.contact_resistance + resistance