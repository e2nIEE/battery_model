import pytest

from battery_model.battery_parameters import BatteryParameters


def test_battery_parameters_uses_default_values():
    params = BatteryParameters()

    assert params.num_sei_segments == 10
    assert params.nominal_capacity == 4.9
    assert params.nominal_voltage == 3.6
    assert params.reference_temperature == 293.15


def test_battery_parameters_accepts_custom_values():
    params = BatteryParameters(
        num_sei_segments=5,
        nominal_capacity=5.0,
        nominal_voltage=3.7,
    )

    assert params.num_sei_segments == 5
    assert params.nominal_capacity == 5.0
    assert params.nominal_voltage == 3.7


@pytest.mark.parametrize("num_sei_segments", [0, 1, -1])
def test_battery_parameters_rejects_invalid_num_sei_segments(
    num_sei_segments: int,
):
    with pytest.raises(ValueError, match="num_sei_segments must be >= 2"):
        BatteryParameters(num_sei_segments=num_sei_segments)