import numpy as np
import math

from battery_model.aging import (
    calculate_bv_current_density,
    calculate_capacity_loss_derivative,
    calculate_crack_surface_area_derivative,
    calculate_diffusion_coefficient,
    calculate_sei_overpotential,
    calculate_sei_thickness_derivative,
    calculate_soc_derivative_for_cracks,
    calculate_solvent_concentration_derivatives,
)
from battery_model.battery_parameters import BatteryParameters, PHI_EQ_SEI, PHI_NEG
from battery_model.state import BatteryState
from battery_model.utils import arrhenius_rate_factor


def make_state(params: BatteryParameters | None = None) -> BatteryState:
    params = params or BatteryParameters()

    return BatteryState(
        rc_voltage_1=0.1,
        rc_voltage_2=0.2,
        rc_voltage_3=0.3,
        soc=0.5,
        temperature=params.reference_temperature,
        solvent_concentration=np.linspace(
            0.5 * params.std_solvent_concentration,
            params.std_solvent_concentration,
            params.num_sei_segments,
            dtype=float,
        ),
        sei_thickness=params.initial_sei_thickness,
        crack_surface_area=params.minimum_crack_surface_area,
        capacity_loss=0.01 * params.nominal_capacity,
    )


def test_calculate_sei_overpotential_below_soc_range():
    params = BatteryParameters()
    state = make_state(params)
    oversizing = 0.1
    halfcell_potential = 0.2

    state.soc = 0.0
    result_lower = calculate_sei_overpotential(state, oversizing, halfcell_potential)

    state.soc = 1.0 + oversizing
    result_upper = calculate_sei_overpotential(state, oversizing, halfcell_potential)

    expected_lower = halfcell_potential + PHI_NEG[0] - PHI_EQ_SEI
    expected_upper = halfcell_potential + PHI_NEG[-1] - PHI_EQ_SEI

    assert np.isclose(result_lower, expected_lower)
    assert np.isclose(result_upper, expected_upper)


def test_calculate_sei_overpotential_within_soc_range():
    state = make_state()
    state.soc = 0.5
    oversizing = 0.1
    halfcell_potential = 0.2

    scaled_soc = state.soc / (1.0 + oversizing)
    index = math.floor(scaled_soc * 1000 + 0.5)

    expected = halfcell_potential + PHI_NEG[index] - PHI_EQ_SEI

    result = calculate_sei_overpotential(state, oversizing, halfcell_potential)

    assert np.isclose(result, expected)


def test_calculate_sei_overpotential_above_soc_range():
    state = make_state()
    state.soc = 1.2
    oversizing = 0.1
    halfcell_potential = 0.2

    expected = halfcell_potential + PHI_NEG[-1] - PHI_EQ_SEI

    result = calculate_sei_overpotential(state, oversizing, halfcell_potential)

    assert np.isclose(result, expected)


def test_calculate_bv_current_density_matches_formula():
    params = BatteryParameters()
    state = make_state()
    overpotential = 0.05

    arrhenius_factor = arrhenius_rate_factor(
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
                     * arrhenius_factor * bv_current_density)

    expected_sei = (common_factor* (state.solvent_concentration[0] / params.std_solvent_concentration)
                    ** (1.0 - params.sei_transfer_coefficient))
    expected_crack = common_factor

    result_sei, result_crack = calculate_bv_current_density(state, overpotential, params)

    assert np.isclose(result_sei, expected_sei)
    assert np.isclose(result_crack, expected_crack)


def test_calculate_bv_current_density_is_zero_at_zero_overpotential():
    params = BatteryParameters()
    state = make_state(params)

    sei_current_density, crack_current_density = calculate_bv_current_density(
        state=state,
        overpotential=0.0,
        params=params,
    )

    assert np.isclose(sei_current_density, 0.0)
    assert np.isclose(crack_current_density, 0.0)


def test_calculate_sei_thickness_derivative():
    params = BatteryParameters()
    sei_bv_current_density = 1.25e-9

    expected = (
        -sei_bv_current_density * params.sei_molar_volume / (2.0 * params.charge_number * params.faraday_constant)
    )

    result = calculate_sei_thickness_derivative(sei_bv_current_density, params)

    assert np.isclose(result, expected)


def test_calculate_diffusion_coefficient():
    params = BatteryParameters()
    temperature = 310.0

    expected = params.diffusion_coefficient_0 * arrhenius_rate_factor(
        activation_energy=params.activation_energy_diffusion,
        temperature=temperature,
        reference_temperature=params.reference_temperature,
        gas_constant=params.gas_constant,
    )

    result = calculate_diffusion_coefficient(temperature, params)

    assert np.isclose(result, expected)


def test_calculate_diffusion_coefficient_at_reference_temperature():
    params = BatteryParameters()

    result = calculate_diffusion_coefficient(
        temperature=params.reference_temperature,
        params=params,
    )

    assert np.isclose(result, params.diffusion_coefficient_0)


def test_calculate_solvent_concentration_derivatives_matches_closed_form():
    params = BatteryParameters(num_sei_segments=3, sei_porosity=0.5)
    state = make_state(params)
    state.sei_thickness = 2.0e-7
    sei_thickness_derivative = 0.2
    diffusion_coefficient = 3.0e-14
    sei_bv_current_density = 2.5e-10

    concentration = state.solvent_concentration
    num_segments = len(concentration)
    segment_length = state.sei_thickness / num_segments

    expected = np.zeros_like(concentration)
    expected[0] = (((sei_bv_current_density / (params.charge_number * params.faraday_constant)
                     + diffusion_coefficient * (concentration[1] - concentration[0]) / segment_length) / segment_length
                    - concentration[0] * sei_thickness_derivative / state.sei_thickness) / params.sei_porosity)
    expected[1] = ((diffusion_coefficient * (concentration[2] - 2.0 * concentration[1]
                                             + concentration[0]) / segment_length ** 2
                    - concentration[1] * sei_thickness_derivative / state.sei_thickness) / params.sei_porosity)

    expected[2] = (diffusion_coefficient * (params.std_solvent_concentration - 2.0 * concentration[2]
                                            + concentration[1]) / segment_length ** 2
                   - concentration[2] * sei_thickness_derivative / state.sei_thickness) / params.sei_porosity

    result = calculate_solvent_concentration_derivatives(
        state=state,
        sei_thickness_derivative=sei_thickness_derivative,
        diffusion_coefficient=diffusion_coefficient,
        sei_bv_current_density=sei_bv_current_density,
        params=params,
    )

    assert np.allclose(result, expected)


def test_calculate_soc_derivative_for_cracks_at_lower_threshold():
    params = BatteryParameters()
    state = make_state(params)
    state.crack_surface_area = 0.99 * params.minimum_crack_surface_area

    result = calculate_soc_derivative_for_cracks(
        current=-2.0,
        state=state,
        params=params,
    )

    assert result == 0.0


def test_calculate_soc_derivative_for_cracks_at_upper_threshold():
    params = BatteryParameters()
    state = make_state(params)
    state.crack_surface_area = 1.01 * params.minimum_crack_surface_area
    current = -2.0

    result = calculate_soc_derivative_for_cracks(
        current=current,
        state=state,
        params=params,
    )

    expected = current / (params.nominal_capacity * 3600.0)

    assert np.isclose(result, expected)


def test_calculate_soc_derivative_for_cracks_below_threshold():
    params = BatteryParameters()
    state = make_state()
    state.crack_surface_area = 0.5 * params.minimum_crack_surface_area
    current = -2.0

    result = calculate_soc_derivative_for_cracks(current, state, params)

    assert result == 0.0


def test_calculate_soc_derivative_for_cracks_transition_region():
    params = BatteryParameters()
    state = make_state()
    state.crack_surface_area = params.minimum_crack_surface_area
    current = -2.0

    weight = ((state.crack_surface_area - 0.99 * params.minimum_crack_surface_area)
              / (0.02 * params.minimum_crack_surface_area))

    expected = weight * current / (params.nominal_capacity * 3600.0)

    result = calculate_soc_derivative_for_cracks(current, state, params)

    assert np.isclose(result, expected)


def test_calculate_soc_derivative_for_cracks_during_charge():
    params = BatteryParameters()
    state = make_state()
    current = 2.0

    expected = current / (params.nominal_capacity * 3600.0)

    result = calculate_soc_derivative_for_cracks(current, state, params)

    assert np.isclose(result, expected)


def test_calculate_crack_surface_area_derivative_matches_closed_form():
    params = BatteryParameters()
    state = make_state()
    state.temperature = params.reference_temperature - 10.0
    current = 3.0
    crack_bv_current_density = 2.5e-10

    soc_time_derivative = calculate_soc_derivative_for_cracks(current=current, state=state, params=params)

    delta2_low, delta2_ref, delta2_high = params.delta2_temperature
    delta2 = delta2_ref + (delta2_ref - delta2_low) * (state.temperature - params.reference_temperature) / 25.0
    str_fac = params.strain_factor[1]

    expected_crack_growth = (2.0 * params.active_surface_area * np.sqrt(params.delta1**2 / 4.0 + params.delta1 * delta2
                                                                        * state.crack_surface_area
                                                                        / params.active_surface_area)
                             * str_fac * soc_time_derivative)
    expected_sei_growth = (state.crack_surface_area * params.crack_surface_factor * params.sei_molar_volume
                           / state.sei_thickness
                           * crack_bv_current_density / (2.0 * params.charge_number * params.faraday_constant))

    expected = expected_crack_growth + expected_sei_growth

    result = calculate_crack_surface_area_derivative(
        current=current,
        state=state,
        crack_bv_current_density=crack_bv_current_density,
        params=params,
    )

    assert np.isclose(result, expected)


def test_calculate_crack_surface_area_derivative_at_low_soc():
    params = BatteryParameters()
    state = make_state()
    state.soc = 0.2
    state.temperature = params.reference_temperature - 10.0
    current = 3.0
    crack_bv_current_density = 2.5e-10

    soc_time_derivative = calculate_soc_derivative_for_cracks(current=current, state=state, params=params)

    delta2_low, delta2_ref, delta2_high = params.delta2_temperature
    delta2 = delta2_ref + (delta2_ref - delta2_low) * (state.temperature - params.reference_temperature) / 25.0
    str_fac = params.strain_factor[0]

    expected_crack_growth = (2.0 * params.active_surface_area * np.sqrt(params.delta1**2 / 4.0 + params.delta1 * delta2
                                                                        * state.crack_surface_area
                                                                        / params.active_surface_area)
                             * str_fac * soc_time_derivative)
    expected_sei_growth = (state.crack_surface_area * params.crack_surface_factor * params.sei_molar_volume
                           / state.sei_thickness
                           * crack_bv_current_density / (2.0 * params.charge_number * params.faraday_constant))

    expected = expected_crack_growth + expected_sei_growth

    result = calculate_crack_surface_area_derivative(
        current=current,
        state=state,
        crack_bv_current_density=crack_bv_current_density,
        params=params,
    )

    assert np.isclose(result, expected)


def test_calculate_crack_surface_area_derivative_at_high_soc():
    params = BatteryParameters()
    state = make_state()
    state.soc = 0.8
    state.temperature = params.reference_temperature - 10.0
    current = 3.0
    crack_bv_current_density = 2.5e-10

    soc_time_derivative = calculate_soc_derivative_for_cracks(current=current, state=state, params=params)

    delta2_low, delta2_ref, delta2_high = params.delta2_temperature
    delta2 = delta2_ref + (delta2_ref - delta2_low) * (state.temperature - params.reference_temperature) / 25.0
    str_fac = params.strain_factor[2]

    expected_crack_growth = (2.0 * params.active_surface_area * np.sqrt(params.delta1**2 / 4.0 + params.delta1 * delta2
                                                                        * state.crack_surface_area
                                                                        / params.active_surface_area)
                             * str_fac * soc_time_derivative)
    expected_sei_growth = (state.crack_surface_area * params.crack_surface_factor * params.sei_molar_volume
                           / state.sei_thickness
                           * crack_bv_current_density / (2.0 * params.charge_number * params.faraday_constant))

    expected = expected_crack_growth + expected_sei_growth

    result = calculate_crack_surface_area_derivative(
        current=current,
        state=state,
        crack_bv_current_density=crack_bv_current_density,
        params=params,
    )

    assert np.isclose(result, expected)


def test_calculate_crack_surface_area_derivative_above_reference_temperature():
    params = BatteryParameters()
    state = make_state()
    state.temperature = params.reference_temperature + 10.0
    current = 3.0
    crack_bv_current_density = 2.5e-10

    soc_time_derivative = calculate_soc_derivative_for_cracks(current=current, state=state, params=params)

    delta2_low, delta2_ref, delta2_high = params.delta2_temperature
    delta2 = delta2_ref + (delta2_high - delta2_ref) * 10.0 / 25.0
    str_fac = params.strain_factor[1]

    expected_crack_growth = (2.0 * params.active_surface_area * np.sqrt(params.delta1**2 / 4.0 + params.delta1 * delta2
                                                                        * state.crack_surface_area
                                                                        / params.active_surface_area)
                             * str_fac * soc_time_derivative)
    expected_sei_growth = (state.crack_surface_area * params.crack_surface_factor * params.sei_molar_volume
                           / state.sei_thickness
                           * crack_bv_current_density / (2.0 * params.charge_number * params.faraday_constant))

    expected = expected_crack_growth + expected_sei_growth

    result = calculate_crack_surface_area_derivative(
        current=current,
        state=state,
        crack_bv_current_density=crack_bv_current_density,
        params=params,
    )

    assert np.isclose(result, expected)


def test_calculate_capacity_loss_derivative():
    params = BatteryParameters()
    state = make_state()
    sei_bv_current_density = 2.0e-9
    crack_bv_current_density = 3.0e-10

    expected = (-(params.active_surface_area * sei_bv_current_density + state.crack_surface_area
                  * params.crack_surface_factor * crack_bv_current_density) / (params.charge_number * 3600.0))

    result = calculate_capacity_loss_derivative(
        sei_bv_current_density=sei_bv_current_density,
        crack_bv_current_density=crack_bv_current_density,
        state=state,
        params=params,
    )

    assert np.isclose(result, expected)
