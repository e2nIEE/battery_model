import numpy as np

from battery_model.battery_parameters import U_OCV_VS_SOC, BatteryParameters
from battery_model.circuit import (
    calculate_ocv,
    calculate_rc_resistances,
    calculate_rc_voltage_derivatives,
    calculate_remaining_capacity,
    calculate_soc_derivative,
    calculate_terminal_voltage,
)
from battery_model.state import BatteryState
from battery_model.utils import arrhenius_resistance_factor


def make_state(params: BatteryParameters | None = None) -> BatteryState:
    params = params or BatteryParameters()
    return BatteryState(
        rc_voltage_1=0.05,
        rc_voltage_2=0.08,
        rc_voltage_3=0.12,
        soc=0.5,
        temperature=params.reference_temperature,
        solvent_concentration=np.linspace(
            0.5 * params.std_solvent_concentration,
            params.std_solvent_concentration,
            params.num_sei_segments,
            dtype=float,
        ),
        sei_thickness=params.initial_sei_thickness,
        crack_surface_area=0.1 * params.active_surface_area,
        capacity_loss=0.02 * params.nominal_capacity,
    )


def test_calculate_remaining_capacity():
    params = BatteryParameters()
    state = make_state(params)

    expected = params.nominal_capacity - state.capacity_loss

    result = calculate_remaining_capacity(state, params)

    assert np.isclose(result, expected)


def test_calculate_remaining_capacity_without_capacity_loss():
    params = BatteryParameters()
    state = make_state(params)
    state.capacity_loss = 0.0

    result = calculate_remaining_capacity(state, params)

    assert np.isclose(result, params.nominal_capacity)


def test_calculate_rc_resistances_matches_arrhenius_formula():
    params = BatteryParameters()
    state = make_state(params)
    state.temperature = params.reference_temperature + 15.0

    expected_r1 = params.r1_0 * arrhenius_resistance_factor(
        activation_energy=params.activation_energy_r1,
        temperature=state.temperature,
        reference_temperature=params.reference_temperature,
        gas_constant=params.gas_constant,
    )
    expected_r2 = params.r2_0 * arrhenius_resistance_factor(
        activation_energy=params.activation_energy_r2,
        temperature=state.temperature,
        reference_temperature=params.reference_temperature,
        gas_constant=params.gas_constant,
    )
    expected_r3 = params.r3_0 * arrhenius_resistance_factor(
        activation_energy=params.activation_energy_r3,
        temperature=state.temperature,
        reference_temperature=params.reference_temperature,
        gas_constant=params.gas_constant,
    )

    result = calculate_rc_resistances(state, params)

    assert np.allclose(result, (expected_r1, expected_r2, expected_r3))


def test_calculate_rc_voltage_derivatives():
    params = BatteryParameters()
    state = make_state(params)
    current = 2.0
    r1, r2, r3 = calculate_rc_resistances(state, params)

    expected = (
        current / params.c1 - state.rc_voltage_1 / (r1 * params.c1),
        current / params.c2 - state.rc_voltage_2 / (r2 * params.c2),
        current / params.c3 - state.rc_voltage_3 / (r3 * params.c3),
    )

    result = calculate_rc_voltage_derivatives(current, state, r1, r2, r3, params)

    assert np.allclose(result, expected)


def test_calculate_ocv_at_zero_soc():
    soc = 0.0
    index = 1

    expected = (U_OCV_VS_SOC[index - 1] + (U_OCV_VS_SOC[index] - U_OCV_VS_SOC[index - 1]) / 100.0
                * (soc * 100.0 - index + 1)) * 0.001

    result = calculate_ocv(soc)

    assert np.isclose(result, expected)


def test_calculate_ocv_at_full_soc():
    soc = 1.0
    index = 100

    expected = (U_OCV_VS_SOC[index - 1] + (U_OCV_VS_SOC[index] - U_OCV_VS_SOC[index - 1]) / 100.0
                * (soc * 100.0 - index + 1)) * 0.001

    result = calculate_ocv(soc)

    assert np.isclose(result, expected)


def test_calculate_ocv_with_linear_interpolation():
    soc = 0.325
    index = 33

    expected = (U_OCV_VS_SOC[index - 1] + (U_OCV_VS_SOC[index] - U_OCV_VS_SOC[index - 1]) / 100.0
                * (soc * 100.0 - index + 1)) * 0.001

    result = calculate_ocv(soc)

    assert np.isclose(result, expected)


def test_calculate_terminal_voltage():
    state = make_state(BatteryParameters())
    current = 1.5
    ocv = 3.7
    internal_resistance = 0.02

    expected = ocv + internal_resistance * current + state.rc_voltage_1 + state.rc_voltage_2 + state.rc_voltage_3

    result = calculate_terminal_voltage(current, ocv, internal_resistance, state)

    assert np.isclose(result, expected)


def test_calculate_soc_derivative_with_positive_current():
    params = BatteryParameters()
    current = 4.9

    expected = current / (params.nominal_capacity * 3600.0)

    result = calculate_soc_derivative(current, params)

    assert np.isclose(result, expected)


def test_calculate_soc_derivative_with_negative_current():
    params = BatteryParameters()
    current = -4.9

    expected = current / (params.nominal_capacity * 3600.0)

    result = calculate_soc_derivative(current, params)

    assert np.isclose(result, expected)
