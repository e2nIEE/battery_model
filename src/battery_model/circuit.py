"""
Equivalent circuit model.
"""

from .battery_parameters import BatteryParameters, U_OCV_VS_SOC
from .state import BatteryState
from .utils import arrhenius_resistance_factor


def calculate_remaining_capacity(
    state: BatteryState,
    params: BatteryParameters,
) -> float:
    """
    Calculates remaining battery capacity.

    Parameters
    ----------
    state:
        Battery state.
    params:
        Battery parameters.

    Returns
    -------
    float:
        Remaining battery capacity.
    """

    return params.nominal_capacity - state.capacity_loss


def calculate_rc_resistances(
    state: BatteryState,
    params: BatteryParameters,
) -> tuple[float, float, float]:
    """
    Calculates RC resistances.

    Parameters
    ----------
    state:
        Battery state.
    params:
        Battery parameters.

    Returns
    -------
    float:
        RC resistances.
    """

    factor_r1 = arrhenius_resistance_factor(
        activation_energy=params.activation_energy_r1,
        temperature=state.temperature,
        reference_temperature=params.reference_temperature,
        gas_constant=params.gas_constant,
    )

    factor_r2 = arrhenius_resistance_factor(
        activation_energy=params.activation_energy_r2,
        temperature=state.temperature,
        reference_temperature=params.reference_temperature,
        gas_constant=params.gas_constant,
    )

    factor_r3 = arrhenius_resistance_factor(
        activation_energy=params.activation_energy_r3,
        temperature=state.temperature,
        reference_temperature=params.reference_temperature,
        gas_constant=params.gas_constant,
    )

    return params.r1_0 * factor_r1, params.r2_0 * factor_r2, params.r3_0 * factor_r3


def calculate_rc_voltage_derivatives(
    current: float,
    state: BatteryState,
    r1: float,
    r2: float,
    r3: float,
    params: BatteryParameters,
) -> tuple[float, float, float]:
    """
    Calculates RC voltage time derivatives.

    Parameters
    ----------
    current:
        Battery current.
    r1:
        RC resistance 1.
    r2:
        RC resistance 2.
    r3:
        RC resistance 3.
    state:
        Battery state.
    params:
        Battery parameters.

    Returns
    -------
    tuple[float, float, float]:
        RC voltage time derivatives.
    """

    du1 = current / params.c1 - state.rc_voltage_1 / (r1 * params.c1)
    du2 = current / params.c2 - state.rc_voltage_2 / (r2 * params.c2)
    du3 = current / params.c3 - state.rc_voltage_3 / (r3 * params.c3)

    return du1, du2, du3


def calculate_ocv(
    soc: float,
) -> float:
    """
    Calculates open-circuit voltage.

    Parameters
    ----------
    soc:
        State of charge.

    Returns
    -------
    float
        Open-circuit voltage.
    """
    # Position in lookup table (1% state-of-charge resolution)
    position = soc * 100.0

    index = 1
    while index < 100 and index < position:
        index += 1

    voltage_mv = (U_OCV_VS_SOC[index - 1] + (U_OCV_VS_SOC[index] - U_OCV_VS_SOC[index - 1])
                  / 100.0 * (soc * 100.0 - index + 1))

    return voltage_mv * 0.001


def calculate_terminal_voltage(
    current: float,
    ocv: float,
    internal_resistance: float,
    state: BatteryState,
) -> float:
    """
    Calculates battery terminal voltage.

    Parameters
    ----------
    current:
        Battery current.
    ocv:
        Battery open-circuit voltage.
    internal_resistance:
        Battery internal resistance
    state:
        Battery state.

    Returns
    -------
    float:
        Battery voltage.
    """

    return (ocv + internal_resistance * current + state.rc_voltage_1 + state.rc_voltage_2
            + state.rc_voltage_3)


def calculate_soc_derivative(
    current: float,
    params: BatteryParameters
) -> float:
    """
    Calculates state-of-charge time derivative.

    Parameters
    ----------
    current:
        Battery current.
    params:
        Battery parameters.

    Returns
    -------
    float:
        State-of-charge time derivative.
    """

    return current / (params.nominal_capacity * 3600.0)