import numpy as np

from battery_model.solver_parameters import SolverParameters, create_absolute_tolerances


def test_create_absolute_tolerances_returns_expected_shape_and_values():
    num_sei_segments = 4

    result = create_absolute_tolerances(num_sei_segments)

    expected = np.array(
        [
            1e-4,
            1e-4,
            1e-4,
            1e-5,
            1e-2,
            *([1e-8] * num_sei_segments),
            1e-12,
            1e-4,
            1e-8,
        ]
    )

    assert result.shape == (5 + num_sei_segments + 3,)
    assert np.array_equal(result, expected)


def test_solver_parameters_defaults_are_as_expected():
    params = SolverParameters(absolute_tolerances=np.array([1e-3, 1e-3]))

    assert params.relative_tolerance == 1e-6
    assert params.method == "BDF"
    assert params.first_step == 1e-4
    assert params.maximum_step == np.inf
    assert np.array_equal(params.absolute_tolerances, np.array([1e-3, 1e-3]))


def test_solver_parameters_can_be_initialized_with_custom_values():
    tolerances = np.array([1e-5, 1e-5, 1e-5])
    params = SolverParameters(
        absolute_tolerances=tolerances,
        relative_tolerance=1e-8,
        method="Radau",
        first_step=0.01,
        maximum_step=1.0,
    )

    assert params.absolute_tolerances is tolerances
    assert params.relative_tolerance == 1e-8
    assert params.method == "Radau"
    assert params.first_step == 0.01
    assert params.maximum_step == 1.0
