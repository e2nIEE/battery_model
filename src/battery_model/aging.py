"""
SEI aging model.
"""

import logging
logger = logging.getLogger(__name__)

import math
import numpy as np

from .battery_parameters import BatteryParameters, PHI_EQ_SEI, PHI_NEG
from .state import BatteryState
from .utils import arrhenius_rate_factor


def calculate_sei_overpotential(
    state: BatteryState,
    oversizing: float,
    halfcell_potential: float,
) -> float:
    """
    Calculates SEI overpotential.

    Parameters
    ----------
    state:
        Battery state.
    oversizing:
        Negative electrode oversizing.
    halfcell_potential:
        Half-cell potential of negative electrode.

    Returns
    -------
    float:
        SEI overpotential.
    """

    scaled_soc = state.soc / (1.0 + oversizing)

    if scaled_soc < 0.0:
        phi_neg = PHI_NEG[0]
    elif scaled_soc > 1.0:
        phi_neg = PHI_NEG[-1]
    else:
        index = math.floor(scaled_soc * 1000 + 0.5)
        phi_neg = PHI_NEG[index]

    return halfcell_potential + phi_neg - PHI_EQ_SEI


def calculate_bv_current_density(
    state: BatteryState,
    overpotential: float,
    params: BatteryParameters,
) -> tuple[float, float]:
    """
    Calculates Butler-Volmer current densities for SEI growth (electrode surface and cracks).

    Parameters
    ----------
    state:
        Battery state.
    overpotential:
        SEI overpotential.
    params:
        Battery parameters.

    Returns
    -------
    sei_bv_current_density:
        Butler-Volmer current density from electrode surface.
    crack_bv_current_density:
        Butler-Volmer current density from cracks.
    """

    arrhenius_factor_ = arrhenius_rate_factor(
        activation_energy=params.activation_energy_bv,
        temperature=state.temperature,
        reference_temperature=params.reference_temperature,
        gas_constant=params.gas_constant,
    )

    exponent = (
            params.charge_number * params.faraday_constant * overpotential / (params.gas_constant * state.temperature)
    )

    bv_current_density = (
            np.exp(params.sei_transfer_coefficient * exponent)
            - np.exp(-(1.0 - params.sei_transfer_coefficient) * exponent)
    )

    common_factor = (params.std_exchange_current_density * state.soc**params.sei_transfer_coefficient
                     * arrhenius_factor_ * bv_current_density)

    sei_bv_current_density = (common_factor * (state.solvent_concentration[0] / params.std_solvent_concentration)
                              **(1.0 - params.sei_transfer_coefficient))

    crack_bv_current_density = common_factor

    return sei_bv_current_density, crack_bv_current_density


def calculate_sei_thickness_derivative(
    sei_bv_current_density: float,
    params: BatteryParameters,
) -> float:
    """
    Calculates SEI thickness time derivative.

    Parameters
    ----------
    sei_bv_current_density:
        Butler-Volmer current density from SEI.
    params:
        Battery parameters.

    Returns
    -------
    float:
        SEi thickness time derivative.
    """

    return (-sei_bv_current_density * params.sei_molar_volume
            / (2.0 * params.charge_number * params.faraday_constant))


def calculate_diffusion_coefficient(
    temperature: float,
    params: BatteryParameters,
) -> float:
    """
    Calculates solvent diffusion coefficient in the SEI.

    Parameters
    ----------
    temperature:
        Battery temperature.
    params:
        Battery parameters.

    Returns
    -------
    float:
        Solvent diffusion coefficient
    """

    return (params.diffusion_coefficient_0 *
            arrhenius_rate_factor(
                activation_energy=params.activation_energy_diffusion,
                temperature=temperature,
                reference_temperature=params.reference_temperature,
                gas_constant=params.gas_constant)
            )


def calculate_solvent_concentration_derivatives(
    state: BatteryState,
    sei_thickness_derivative: float,
    diffusion_coefficient: float,
    sei_bv_current_density: float,
    params: BatteryParameters,
) -> np.ndarray:
    """
    Calculates solvent concentration time derivatives in the SEI.

    Parameters
    ----------
    state:
        Battery state.
    sei_thickness_derivative :
        SEI thickness time derivative.
    diffusion_coefficient :
        Solvent diffusion coefficient.
    sei_bv_current_density:
        Butler-Volmer current density from SEI.
    params:
        Battery parameters.

    Returns
    -------
    np.ndarray:
        Solvent concentration time derivatives.
    """

    concentration = state.solvent_concentration

    num_segments = len(concentration)

    derivatives = np.zeros_like(concentration)

    segment_length = state.sei_thickness / num_segments

    # ------------------------------------------------------------------
    # Electrode / SEI interface
    # ------------------------------------------------------------------

    derivatives[0] = (((sei_bv_current_density / (params.charge_number * params.faraday_constant)
                       + diffusion_coefficient * (concentration[1] - concentration[0]) / segment_length)
                       / segment_length
                       - concentration[0] * sei_thickness_derivative / state.sei_thickness) / params.sei_porosity)

    # ------------------------------------------------------------------
    # Inner segments
    # ------------------------------------------------------------------

    for i in range(1, num_segments - 1):
        derivatives[i] = ((diffusion_coefficient * (concentration[i + 1] - 2.0 * concentration[i]
                                                    + concentration[i - 1]) / segment_length**2
                           - concentration[i] * sei_thickness_derivative / state.sei_thickness) / params.sei_porosity)

    # ------------------------------------------------------------------
    # Electrolyte / SEI interface
    # ------------------------------------------------------------------

    derivatives[-1] = (diffusion_coefficient * (params.std_solvent_concentration - 2.0 * concentration[-1]
                                                + concentration[-2]) / segment_length**2
                       - concentration[-1] * sei_thickness_derivative / state.sei_thickness) / params.sei_porosity

    return derivatives


def calculate_soc_derivative_for_cracks(
    current: float,
    state: BatteryState,
    params: BatteryParameters,
) -> float:
    """
    Calculates state-of-charge time derivative used in crack growth model.
    During discharge only the reversible crack fraction contributes.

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
    float:
        State-of-charge time derivative.
    """

    if current <= 0.0:
        if state.crack_surface_area < 0.99 * params.minimum_crack_surface_area:
            return 0.0

        if state.crack_surface_area < 1.01 * params.minimum_crack_surface_area:
            return (
                (state.crack_surface_area - 0.99 * params.minimum_crack_surface_area)
                / (0.02 * params.minimum_crack_surface_area)
                * current / (params.nominal_capacity * 3600.0)
            )

    return current / (params.nominal_capacity * 3600.0)


def calculate_crack_surface_area_derivative(
    current: float,
    state: BatteryState,
    crack_bv_current_density: float,
    params: BatteryParameters,
) -> float:
    """
    Calculates crack surface area time derivative.

    Parameters
    ----------
    current:
        Battery current.
    state:
        Battery state.
    crack_bv_current_density:
        Butler-Volmer current density from cracks.
    params:
        Battery parameters.

    Returns
    -------
    float:
        Crack surface area time derivative.
    """

    soc_time_derivative = calculate_soc_derivative_for_cracks(
        current=current,
        state=state,
        params=params
    )

    delta2_low, delta2_ref, delta2_high = params.delta2_temperature

    if state.temperature <= params.reference_temperature:
        delta2 = (delta2_ref + (delta2_ref - delta2_low) * (state.temperature - params.reference_temperature) / 25.0)
    else:
        delta2 = (delta2_ref + (delta2_high - delta2_ref) * (state.temperature - params.reference_temperature) / 25.0)

    if state.soc <= 0.25:
        str_fac = params.strain_factor[0]
    elif 0.25 < state.soc <= 0.5:
        str_fac = params.strain_factor[1]
    else:
        str_fac = params.strain_factor[2]

    crack_growth = (2.0 * params.active_surface_area * np.sqrt(params.delta1**2 / 4.0 + params.delta1 * delta2
                                                               * state.crack_surface_area / params.active_surface_area)
                    * str_fac * soc_time_derivative)

    sei_growth = (state.crack_surface_area * params.crack_surface_factor * params.sei_molar_volume
                  / state.sei_thickness
                  * crack_bv_current_density / (2.0 * params.charge_number * params.faraday_constant))

    return crack_growth + sei_growth


def calculate_capacity_loss_derivative(
    sei_bv_current_density: float,
    crack_bv_current_density: float,
    state: BatteryState,
    params: BatteryParameters,
) -> float:
    """
    Calculates capacity loss time derivative.

    Parameters
    ----------
    sei_bv_current_density:
        Butler-Volmer current density from SEI.
    crack_bv_current_density:
        Butler-Volmer current density from cracks.
    state:
        Battery state.
    params:
        Battery parameters.

    Returns
    -------
    float:
        Capacity loss time derivative.
    """

    return (-(params.active_surface_area * sei_bv_current_density
                    + state.crack_surface_area * params.crack_surface_factor * crack_bv_current_density)
            / (params.charge_number * 3600.0))