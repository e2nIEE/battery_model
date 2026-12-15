import numpy as np

from battery_model.battery_parameters import BatteryParameters
from battery_model.state import BatteryState


def make_state(num_sei_segments: int = 3) -> BatteryState:
    params = BatteryParameters(num_sei_segments=num_sei_segments)

    return BatteryState(
        rc_voltage_1=0.1 * params.r1_0,
        rc_voltage_2=0.2 * params.r2_0,
        rc_voltage_3=0.3 * params.r3_0,
        soc=0.6,
        temperature=params.reference_temperature,
        solvent_concentration=np.linspace(
            500.0,
            params.std_solvent_concentration,
            num_sei_segments,
            dtype=float,
        ),
        sei_thickness=2.0 * params.initial_sei_thickness,
        crack_surface_area=0.1 * params.active_surface_area,
        capacity_loss=0.05 * params.nominal_capacity,
    )


def test_to_array_matches_expected_layout():
    state = make_state(num_sei_segments=3)

    expected = np.concatenate(
        (
            np.array(
                [
                    state.rc_voltage_1,
                    state.rc_voltage_2,
                    state.rc_voltage_3,
                    state.soc,
                    state.temperature,
                ],
                dtype=float,
            ),
            np.asarray(state.solvent_concentration, dtype=float),
            np.array(
                [
                    state.sei_thickness,
                    state.crack_surface_area,
                    state.capacity_loss,
                ],
                dtype=float,
            ),
        )
    )

    result = state.to_array()

    assert np.array_equal(result, expected)
    assert result.shape == (5 + 3 + 3,)


def test_from_array_round_trip():
    original = make_state(num_sei_segments=4)
    vector = original.to_array()
    restored = BatteryState.from_array(vector, num_sei_segments=4)

    assert np.allclose(restored.to_array(), original.to_array())


def test_from_array_preserves_required_state_vector_order():
    num_sei_segments = 2
    state_vector = np.array(
        [
            0.11,
            0.22,
            0.33,
            0.44,
            300.0,
            1000.0,
            2000.0,
            1.0e-8,
            0.5,
            0.25,
        ],
        dtype=float,
    )

    restored = BatteryState.from_array(state_vector, num_sei_segments=num_sei_segments)

    assert restored.rc_voltage_1 == 0.11
    assert restored.rc_voltage_2 == 0.22
    assert restored.rc_voltage_3 == 0.33
    assert restored.soc == 0.44
    assert restored.temperature == 300.0
    assert np.allclose(restored.solvent_concentration, np.array([1000.0, 2000.0]))
    assert restored.sei_thickness == 1.0e-8
    assert restored.crack_surface_area == 0.5
    assert restored.capacity_loss == 0.25
