import numpy as np

from battery_model.battery_parameters import BatteryParameters
from battery_model.utils import (
    StateConstraint,
    _sanitize_case_name,
    arrhenius_rate_factor,
    arrhenius_resistance_factor,
    reset_derivative_at_boundary,
    reset_state_to_boundary,
)


def test_arrhenius_rate_factor_matches_formula():
    params = BatteryParameters()
    temperature = 310.0

    expected = np.exp(
        -params.activation_energy_diffusion
        / params.gas_constant
        * (1.0 / temperature - 1.0 / params.reference_temperature)
    )

    result = arrhenius_rate_factor(
        activation_energy=params.activation_energy_diffusion,
        temperature=temperature,
        reference_temperature=params.reference_temperature,
        gas_constant=params.gas_constant,
    )

    assert np.isclose(result, expected)


def test_arrhenius_resistance_factor_matches_formula():
    params = BatteryParameters()
    temperature = 300.0

    expected = np.exp(
        params.activation_energy_internal_resistance
        / params.gas_constant
        * (1.0 / temperature - 1.0 / params.reference_temperature)
    )

    result = arrhenius_resistance_factor(
        activation_energy=params.activation_energy_internal_resistance,
        temperature=temperature,
        reference_temperature=params.reference_temperature,
        gas_constant=params.gas_constant,
    )

    assert np.isclose(result, expected)


def test_reset_state_to_boundary_projects_state_vector():
    num_sei_segments = 2
    params = BatteryParameters(num_sei_segments=num_sei_segments)
    constraints = {
        "soc": StateConstraint(name="soc", lower=0.0, upper=1.1),
        "crack_surface_area": StateConstraint(
            name="crack_surface_area",
            lower=0.0,
            upper=params.active_surface_area,
        ),
    }
    state_vector = np.array([0.0, 0.0, 0.0, -0.2, 300.0, 1000.0, 2000.0, 1e-8, -0.1, 0.25])
    original_state_vector = state_vector.copy()

    result = reset_state_to_boundary(
        state_vector=state_vector,
        state_constraints=constraints,
        num_sei_segments=num_sei_segments,
    )

    assert result[3] == 0.0
    assert result[-2] == 0.0
    assert np.array_equal(state_vector, original_state_vector)
    assert result is not state_vector

    state_vector = np.array([0.0, 0.0, 0.0, 1.2, 300.0, 1000.0, 2000.0, 1e-8, 1.2 * params.active_surface_area, 0.25])
    original_state_vector = state_vector.copy()

    result = reset_state_to_boundary(
        state_vector=state_vector,
        state_constraints=constraints,
        num_sei_segments=num_sei_segments,
    )

    assert result[3] == 1.1
    assert result[-2] == params.active_surface_area
    assert np.array_equal(state_vector, original_state_vector)
    assert result is not state_vector


def test_reset_derivative_at_boundary_prevents_outward_derivatives():
    num_sei_segments = 2
    params = BatteryParameters(num_sei_segments=num_sei_segments)
    constraints = {
        "soc": StateConstraint(name="soc", lower=0.0, upper=1.1),
        "crack_surface_area": StateConstraint(
            name="crack_surface_area",
            lower=0.0,
            upper=params.active_surface_area,
        ),
    }
    state_vector = np.zeros(5 + num_sei_segments + 3)
    derivatives = np.ones_like(state_vector)

    state_vector[3] = 0.0
    state_vector[-2] = params.active_surface_area
    derivatives[3] = -2.0
    derivatives[-2] = 3.0

    result = reset_derivative_at_boundary(
        state_vector=state_vector,
        derivatives=derivatives,
        state_constraints=constraints,
        num_sei_segments=num_sei_segments,
    )

    assert result[3] == 0.0
    assert result[-2] == 0.0
    assert result[0] == 1.0
    assert result[4] == 1.0

    state_vector[3] = 1.1
    state_vector[-2] = params.active_surface_area
    derivatives[3] = 2.0
    derivatives[-2] = 3.0

    result = reset_derivative_at_boundary(
        state_vector=state_vector,
        derivatives=derivatives,
        state_constraints=constraints,
        num_sei_segments=num_sei_segments,
    )

    assert result[3] == 0.0
    assert result[-2] == 0.0
    assert result[0] == 1.0
    assert result[4] == 1.0


def test_sanitize_case_name_handles_soc_and_special_characters():
    name = "SOC=50%-charge, test"
    result = _sanitize_case_name(name)

    assert result == "SOC50_charge_test"
    assert "=" not in result
    assert " " not in result
