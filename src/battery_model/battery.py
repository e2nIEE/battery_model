"""
Battery model.
This module combines all submodels and provides the right-hand side (RHS) of the differential equation system.
"""

from collections.abc import Callable
import numpy as np

from .aging import (
    calculate_sei_overpotential,
    calculate_bv_current_density,
    calculate_sei_thickness_derivative,
    calculate_diffusion_coefficient,
    calculate_solvent_concentration_derivatives,
    calculate_crack_surface_area_derivative,
    calculate_capacity_loss_derivative,
)
from .battery_parameters import BatteryParameters
from .circuit import (
    calculate_rc_resistances,
    calculate_rc_voltage_derivatives,
    calculate_soc_derivative,
    calculate_ocv,
    calculate_terminal_voltage
)
from .state import BatteryState
from .thermal import calculate_temperature_derivative, calculate_dissipated_power, calculate_internal_resistance
from .utils import get_state_constraints, reset_state_to_boundary



def battery_rhs(
    time: float,
    state_vector: np.ndarray,
    current_profile: Callable[[float], float] | None,
    ambient_temperature: float,
    params: BatteryParameters,
    power: float | None = None,
    num_batteries_series: int = 1,
    num_batteries_parallel: int = 1,
) -> np.ndarray:
    """
    Calculates right-hand side of battery model (time derivatives = partial differential equations).

    Parameters
    ----------
    time:
        Solver time (required by solve_ivp but not used).
    state_vector:
        Solver state.
    current_profile:
        Battery current profile.
    ambient_temperature:
        Ambient temperature.
    params:
        Battery parameters.
    power:
        Requested battery pack power (positive for charging and negative for discharging).
    num_batteries_series:
        Number of batteries in series per parallel string.
    num_batteries_parallel:
        Number of parallel strings in battery pack.

    Returns
    -------
    time_derivatives:
        Time derivatives of state variables.

    Raises
    ------
     ValueError:
        If neither current profile nor power are provided.
    """

    state_constraints = get_state_constraints(params)

    # Reset solver states locally to their boundaries before evaluating derivatives (original state_vector remains
    # unchanged), otherwise, this leads to errors in the derivative calculation.
    # Currently only state of charge and crack surface area are reset.
    reset_state_vector = reset_state_to_boundary(
        state_vector=state_vector,
        state_constraints=state_constraints,
        num_sei_segments=params.num_sei_segments,
    )

    state = BatteryState.from_array(
        reset_state_vector,
        params.num_sei_segments,
    )

    # Get current from profile or from power.
    # If state-of-charge boundaries are exceeded, current is set to zero.
    if power is None:
        if current_profile is None:
            raise ValueError("Either current_profile or power must be provided.")

        current = calculate_battery_current_from_profile(
            time=time,
            current_profile=current_profile,
            state=state,
            params=params,
        )
    else:
        current,_ = calculate_battery_current_from_power(
            power=power,
            state=state,
            params=params,
            num_batteries_series=num_batteries_series,
            num_batteries_parallel=num_batteries_parallel,
        )

    time_derivatives = np.zeros_like(state_vector)

    # -------------------------------------------------------------------------
    # RC voltage time derivatives
    # -------------------------------------------------------------------------

    r1, r2, r3 = calculate_rc_resistances(state, params)

    time_derivatives[0], time_derivatives[1], time_derivatives[2] = calculate_rc_voltage_derivatives(
        current=current,
        state=state,
        r1=r1,
        r2=r2,
        r3=r3,
        params=params,
    )

    # -------------------------------------------------------------------------
    # State-of-charge time derivative
    # -------------------------------------------------------------------------

    time_derivatives[3] = calculate_soc_derivative(current, params)

    # -------------------------------------------------------------------------
    # Temperature time derivative
    # -------------------------------------------------------------------------

    internal_resistance = calculate_internal_resistance(state, params)

    dissipated_power = calculate_dissipated_power(
        current=current,
        state=state,
        internal_resistance=internal_resistance,
        r1=r1,
        r2=r2,
        r3=r3,
    )

    time_derivatives[4] = calculate_temperature_derivative(
        dissipated_power=dissipated_power,
        ambient_temperature=ambient_temperature,
        state=state,
        params=params,
    )

    # -------------------------------------------------------------------------
    # SEI Butler-Volmer current density
    # -------------------------------------------------------------------------

    sei_overpotential = calculate_sei_overpotential(
        state=state,
        oversizing=params.oversizing,
        halfcell_potential=state.rc_voltage_1,
    )

    sei_bv_current_density, crack_bv_current_density = calculate_bv_current_density(
        state=state,
        overpotential=sei_overpotential,
        params=params,
    )

    # -------------------------------------------------------------------------
    # SEI thickness time derivative
    # -------------------------------------------------------------------------

    time_derivatives[-3] = calculate_sei_thickness_derivative(
        sei_bv_current_density=sei_bv_current_density,
        params=params,
    )

    # -------------------------------------------------------------------------
    # Solvent concentration time derivatives
    # -------------------------------------------------------------------------

    diffusion_coefficient = calculate_diffusion_coefficient(
        temperature=state.temperature,
        params=params,
    )

    concentration_derivatives = calculate_solvent_concentration_derivatives(
        state=state,
        sei_thickness_derivative=time_derivatives[-3],
        diffusion_coefficient=diffusion_coefficient,
        sei_bv_current_density=sei_bv_current_density,
        params=params,
    )

    for i, derivative in enumerate(concentration_derivatives):
        time_derivatives[5 + i] = derivative

    # -------------------------------------------------------------------------
    # Crack surface area time derivative
    # -------------------------------------------------------------------------

    time_derivatives[-2] = calculate_crack_surface_area_derivative(
        current=current,
        state=state,
        crack_bv_current_density=crack_bv_current_density,
        params=params,
    )

    # -------------------------------------------------------------------------
    # Capacity loss time derivative
    # -------------------------------------------------------------------------

    time_derivatives[-1] = calculate_capacity_loss_derivative(
        sei_bv_current_density=sei_bv_current_density,
        crack_bv_current_density=crack_bv_current_density,
        state=state,
        params=params,
    )

    return time_derivatives


def calculate_battery_current_from_profile(
    time: float,
    current_profile: Callable[[float], float],
    state: BatteryState,
    params: BatteryParameters,
    apply_soc_limits=True
) -> float:
    """
    Calculates battery current from a current profile.
    If state-of-charge boundaries are exceeded, the battery current is set to 0.0.

    Parameters
    ----------
    time:
        Solver time (required by solve_ivp but not used).
    current_profile:
        Battery current profile.
    state:
        Battery state.
    params:
        Battery parameters.
    apply_soc_limits:
        If 'True' state-of-charge boundaries are applied.

    Returns
    -------
    float:
        Battery current.
    """

    current = current_profile(time)

    if apply_soc_limits:
        state_constraints = get_state_constraints(params)
        soc_constraint = state_constraints["soc"]

        if (
            current > 0.0
            and soc_constraint.upper is not None
            and state.soc >= soc_constraint.upper
        ):
            return 0.0

        if (
            current < 0.0
            and soc_constraint.lower is not None
            and state.soc <= soc_constraint.lower
        ):
            return 0.0

    return current


def calculate_battery_current_from_power(
    power: float,
    state: BatteryState,
    params: BatteryParameters,
    num_batteries_series: int,
    num_batteries_parallel: int,
    apply_soc_limits=True
) -> tuple[float, tuple[str, ...]]:
    """
    Calculates battery current from requested battery pack power.
    If state-of-charge boundaries are exceeded, the battery current is set to 0.0.
    Positive power and current indicate charging; negative values indicate discharging.
    The calculation assumes identical batteries and balanced parallel strings.

    Parameters
    ----------
    power:
        Requested battery pack power.
    state:
        Battery state.
    params:
        Battery parameters.
    num_batteries_series:
        Number of batteries in series per parallel string.
    num_batteries_parallel:
        Number of parallel strings in battery pack.
    apply_soc_limits:
        If 'True' state-of-charge boundaries are applied.

    Returns
    -------
    float:
        Battery current.

    Raises
    ------
    ValueError:
        If battery power or counts are invalid.
    """

    if not np.isfinite(power):
        raise ValueError(f"Power must be finite, got {power}.")

    if num_batteries_series < 1 or num_batteries_parallel < 1:
        raise ValueError("Number of batteries must be >= 1.")

    # Prevent charging or discharging beyond state-of-charge limits
    if apply_soc_limits:
        state_constraints = get_state_constraints(params)
        soc_constraint = state_constraints["soc"]

        if power > 0.0 and soc_constraint.upper is not None and state.soc >= soc_constraint.upper:
            return 0.0, ("soc_limit",)

        if power < 0.0 and soc_constraint.lower is not None and state.soc <= soc_constraint.lower:
            return 0.0, ("soc_limit",)

    _, resistance, u0 = _calculate_battery_voltage_parameters(state, params)

    battery_power = power / (num_batteries_series * num_batteries_parallel)

    if battery_power == 0.0:
        return 0.0, ()

    reasons: list[str] = []

    # Limit charging current per battery
    max_charge_current = params.nominal_capacity * 1.0  # 1 C, in A
    max_charge_power = max_charge_current * (u0 + resistance * max_charge_current)

    if battery_power > max_charge_power:
        battery_power = max_charge_power
        reasons.append("charge_power_limit")

    # Limit discharge power to feasible range of equivalent circuit
    if resistance > 0.0:
        battery_power_min = -(u0**2) / (4.0 * resistance)
        if battery_power < battery_power_min:
            battery_power = battery_power_min
            reasons.append("discharge_power_limit")

    if resistance == 0.0:
        return battery_power / u0, tuple(reasons)

    discriminant = max(u0**2 + 4.0 * resistance * battery_power, 0.0)

    # Numerically stable solution of P = I * (u0 + R * I).
    current = 2.0 * battery_power / (u0 + np.sqrt(discriminant))

    return current, tuple(reasons)


def calculate_battery_electrical_state(
    current: float,
    state: BatteryState,
    params: BatteryParameters,
) -> tuple[float, float]:
    """
    Calculates voltage and internal resistance for a given battery current.

    Parameters
    ----------
    current:
        Battery current.
    state:
        Battery state.
    params:
        Battery parameters.

    Returns
    -------
    tuple[float, float]:
        Battery voltage and internal resistance.

    Raises
    ------
    ValueError:
        If battery current or voltage are invalid.
    """

    if not np.isfinite(current):
        raise ValueError(f"Current must be finite, got {current}.")

    ocv, resistance, _ = _calculate_battery_voltage_parameters(state, params)

    terminal_voltage = calculate_terminal_voltage(
        current=current,
        ocv=ocv,
        internal_resistance=resistance,
        state=state,
    )

    if not np.isfinite(terminal_voltage):
        raise ValueError(f"Voltage must be finite, got {terminal_voltage}.")

    return terminal_voltage, resistance


def _calculate_battery_voltage_parameters(
    state: BatteryState,
    params: BatteryParameters,
) -> tuple[float, float, float]:
    """
    Calculates battery open-circuit voltage, resistance, and voltage.

    Parameters
    ----------
    state:
        Battery state.
    params:
        Battery parameters.

    Returns
    -------
    tuple[float, float, float]:
        Open-circuit voltage, internal resistance, and voltage.

    Raises
    ------
    ValueError:
        If battery voltage or internal resistance are invalid.
    """

    ocv = calculate_ocv(np.clip(state.soc, 0.0, 1.0))
    resistance = calculate_internal_resistance(state, params)
    u0 = ocv + state.rc_voltage_1 + state.rc_voltage_2 + state.rc_voltage_3

    if not np.isfinite(u0) or u0 <= 0.0:
        raise ValueError(f"Invalid battery voltage contribution, got {u0} V.")

    if not np.isfinite(resistance) or resistance < 0.0:
        raise ValueError(f"Invalid internal resistance, got {resistance} Ohm.")

    return ocv, resistance, u0