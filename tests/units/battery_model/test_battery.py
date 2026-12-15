import numpy as np
import pytest

from battery_model.battery import calculate_battery_current_from_profile, calculate_battery_current_from_power
from battery_model.battery_parameters import BatteryParameters
from battery_model.state import BatteryState
from battery_model.utils import get_state_constraints


def make_state(params: BatteryParameters) -> BatteryState:
    return BatteryState(
        rc_voltage_1=0.1 * params.r1_0,
        rc_voltage_2=0.2 * params.r2_0,
        rc_voltage_3=0.3 * params.r3_0,
        soc=0.5,
        temperature=params.reference_temperature,
        solvent_concentration=np.full(
            params.num_sei_segments,
            params.std_solvent_concentration,
            dtype=float,
        ),
        sei_thickness=params.initial_sei_thickness,
        crack_surface_area=0.1 * params.active_surface_area,
        capacity_loss=0.01 * params.nominal_capacity,
    )


def test_calculate_battery_current_from_profile_returns_profile_current():
    params = BatteryParameters()
    state = make_state(params)

    result = calculate_battery_current_from_profile(
        time=10.0,
        current_profile=lambda t: 2.5,
        state=state,
        params=params,
    )

    assert result == 2.5


@pytest.mark.parametrize(
    ("soc_position", "current_profile", "expected_current"),
    [("upper", 2.5, 0.0), ("lower", -2.5, 0.0), ("upper", -2.5, -2.5), ("lower", 2.5, 2.5)],
)
def test_calculate_battery_current_from_profile_respects_soc_limits(
    soc_position: str,
    current_profile: float,
    expected_current: float,
):
    params = BatteryParameters()
    state = make_state(params)

    soc_limits = get_state_constraints(params)["soc"]
    state.soc = getattr(soc_limits, soc_position)

    result = calculate_battery_current_from_profile(
        time=10.0,
        current_profile=lambda t: current_profile,
        state=state,
        params=params,
    )

    assert result == expected_current


def test_calculate_battery_current_from_power_returns_zero_for_zero_power():
    params = BatteryParameters()
    state = make_state(params)

    current, reasons = calculate_battery_current_from_power(
        power=0.0,
        state=state,
        params=params,
        num_batteries_series=1,
        num_batteries_parallel=1,
    )

    assert current == 0.0
    assert reasons == ()


@pytest.mark.parametrize(("power", "expected_sign"), [(1.0, 1), (-1.0, -1)])
def test_calculate_battery_current_from_power_returns_correct_current_direction(
    power: float,
    expected_sign: int,
):
    params = BatteryParameters()
    state = make_state(params)

    current, reasons = calculate_battery_current_from_power(
        power=power,
        state=state,
        params=params,
        num_batteries_series=1,
        num_batteries_parallel=1,
    )

    assert current * expected_sign > 0.0
    assert reasons == ()


@pytest.mark.parametrize(
    ("power", "expected_reason"),
    [(100.0, "charge_power_limit"), (-1000.0, "discharge_power_limit")],
)
def test_calculate_battery_current_from_power_limits_power(
    power: float,
    expected_reason: str,
):
    params = BatteryParameters()
    state = make_state(params)

    current, reasons = calculate_battery_current_from_power(
        power=power,
        state=state,
        params=params,
        num_batteries_series=1,
        num_batteries_parallel=1,
    )

    assert current != 0.0
    assert expected_reason in reasons


@pytest.mark.parametrize(("soc_position", "power"),[("upper", 1.0), ("lower", -1.0)])
def test_calculate_battery_current_from_power_respects_soc_limits(
    soc_position: str,
    power: float,
):
    params = BatteryParameters()
    state = make_state(params)

    soc_limits = get_state_constraints(params)["soc"]
    state.soc = getattr(soc_limits, soc_position)

    current, reasons = calculate_battery_current_from_power(
        power=power,
        state=state,
        params=params,
        num_batteries_series=1,
        num_batteries_parallel=1,
    )

    assert current == 0.0
    assert "soc_limit" in reasons


def test_calculate_battery_current_from_power_raises_for_nan_power():
    params = BatteryParameters()
    state = make_state(params)

    with pytest.raises(ValueError):
        calculate_battery_current_from_power(
            power=float("nan"),
            state=state,
            params=params,
            num_batteries_series=1,
            num_batteries_parallel=1,
        )