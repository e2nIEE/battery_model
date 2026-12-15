import numpy as np

from battery_model.battery_parameters import BatteryParameters
from battery_model.state import BatteryState
from battery_model.thermal import (
    calculate_dissipated_power,
    calculate_internal_resistance,
    calculate_temperature_derivative,
)
from battery_model.utils import arrhenius_resistance_factor


def make_state(params: BatteryParameters | None = None) -> BatteryState:
    params = params or BatteryParameters()

    return BatteryState(
        rc_voltage_1=0.1 * params.r1_0,
        rc_voltage_2=0.15 * params.r2_0,
        rc_voltage_3=0.2 * params.r3_0,
        soc=0.5,
        temperature=params.reference_temperature,
        solvent_concentration=np.linspace(
            0.5 * params.std_solvent_concentration,
            params.std_solvent_concentration,
            params.num_sei_segments,
            dtype=float,
        ),
        sei_thickness=params.initial_sei_thickness,
        crack_surface_area=0.05 * params.active_surface_area,
        capacity_loss=0.02 * params.nominal_capacity,
    )


def test_calculate_temperature_derivative():
    params = BatteryParameters()
    state = make_state(params)
    dissipated_power = 12.0
    ambient_temperature = 293.15

    expected = ((dissipated_power - params.thermal_conductance * (state.temperature - ambient_temperature))
                / params.heat_capacity)

    result = calculate_temperature_derivative(
        dissipated_power=dissipated_power,
        ambient_temperature=ambient_temperature,
        state=state,
        params=params,
    )

    assert np.isclose(result, expected)


def test_calculate_dissipated_power():
    params = BatteryParameters()
    state = make_state(params)
    current = 2.0
    internal_resistance = 0.015
    r1, r2, r3 = params.r1_0, params.r2_0, params.r3_0

    expected = (
        internal_resistance * current**2
        + state.rc_voltage_1**2 / r1
        + state.rc_voltage_2**2 / r2
        + state.rc_voltage_3**2 / r3
    )

    result = calculate_dissipated_power(
        current=current,
        state=state,
        internal_resistance=internal_resistance,
        r1=r1,
        r2=r2,
        r3=r3,
    )

    assert np.isclose(result, expected)


def test_calculate_internal_resistance():
    params = BatteryParameters()
    state = make_state(params)
    state.temperature = params.reference_temperature + 10.0
    resistance = (params.std_internal_resistance *
                  (1.0 + params.resistance_factor * state.capacity_loss / params.nominal_capacity))
    resistance *= arrhenius_resistance_factor(
        activation_energy=params.activation_energy_internal_resistance,
        temperature=state.temperature,
        reference_temperature=params.reference_temperature,
        gas_constant=params.gas_constant,
    )

    expected = params.contact_resistance + resistance

    result = calculate_internal_resistance(state, params)

    assert np.isclose(result, expected)
