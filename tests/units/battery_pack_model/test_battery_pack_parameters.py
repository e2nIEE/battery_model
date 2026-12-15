import pytest
from typing import Any

from battery_pack_model.battery_pack_parameters import BatteryPackParameters


def test_battery_pack_parameters_initialization():
    params = BatteryPackParameters(num_batteries_series=10, num_batteries_parallel=2)

    assert params.num_batteries_series == 10
    assert params.num_batteries_parallel == 2


@pytest.mark.parametrize("value", [0, -1, True, False, 1.0, "10", None])
def test_battery_pack_parameters_invalid_num_batteries_series(
    value: Any,
):
    with pytest.raises(ValueError, match="num_batteries_series"):
        BatteryPackParameters(num_batteries_series=value, num_batteries_parallel=2)


@pytest.mark.parametrize("value", [0, -1, True, False, 1.0, "2", None])
def test_battery_pack_parameters_invalid_num_batteries_parallel(
    value: Any
):
    with pytest.raises(ValueError, match="num_batteries_parallel"):
        BatteryPackParameters(num_batteries_series=10, num_batteries_parallel=value)


def test_battery_pack_parameters_num_batteries():
    params = BatteryPackParameters(num_batteries_series=10, num_batteries_parallel=2)

    assert params.num_batteries == 20