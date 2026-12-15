import numpy as np
import pytest

from battery_model.battery_parameters import BatteryParameters
from battery_model.solver_parameters import SolverParameters, create_absolute_tolerances
from battery_pack_model.battery_pack import BatteryPack, BatteryPackStepResult
from battery_pack_model.battery_pack_parameters import BatteryPackParameters


@pytest.fixture
def battery_parameters():
    return BatteryParameters()


@pytest.fixture
def solver_parameters(battery_parameters):
    return SolverParameters(create_absolute_tolerances(battery_parameters.num_sei_segments))


@pytest.fixture
def battery_pack_parameters():
    return BatteryPackParameters(num_batteries_series=10, num_batteries_parallel=2)


@pytest.fixture
def battery_pack(
    battery_parameters,
    solver_parameters,
    battery_pack_parameters,
):
    return BatteryPack(
        params=battery_parameters,
        solver=solver_parameters,
        battery_pack_params=battery_pack_parameters,
        max_energy=100_000.0,
        min_energy=10_000.0,
        initial_time=0.0,
        initial_soc=0.5,
        ambient_temperature=298.15,
    )


def test_battery_pack_step_result():
    result = BatteryPackStepResult(
        time=900.0,
        requested_power=10_000.0,
        actual_power=9_500.0,
        battery_pack_voltage=500.0,
        battery_pack_current=19.0,
        soc=0.6,
        battery_pack_remaining_capacity=20.0,
        temperature=298.15,
        externally_power_limited=True,
        state_power_limited=False,
        power_limit_reasons=("external_max_power",),
    )

    assert result.time == 900.0
    assert result.requested_power == 10_000.0
    assert result.actual_power == 9_500.0
    assert result.battery_pack_voltage == 500.0
    assert result.battery_pack_current == 19.0
    assert result.soc == 0.6
    assert result.battery_pack_remaining_capacity == 20.0
    assert result.temperature == 298.15
    assert result.externally_power_limited is True
    assert result.state_power_limited is False
    assert result.power_limit_reasons == ("external_max_power",)


def test_battery_pack_initialization(
    battery_pack,
):
    assert battery_pack.max_energy == 100_000.0
    assert battery_pack.min_energy == 10_000.0
    assert battery_pack.time == 0.0
    assert battery_pack.ambient_temperature == 298.15
    assert battery_pack.state.soc == 0.5
    assert battery_pack.state.temperature == 298.15
    assert battery_pack.reset_events == []


def test_battery_pack_initialization_with_default_min_energy(
    battery_parameters,
    solver_parameters,
    battery_pack_parameters,
):
    battery_pack = BatteryPack(
        params=battery_parameters,
        solver=solver_parameters,
        battery_pack_params=battery_pack_parameters,
        max_energy=100_000.0,
        min_energy=None,
        initial_time=0.0,
        initial_soc=0.5,
        ambient_temperature=298.15,
    )

    assert battery_pack.min_energy == 0.0


def test_battery_pack_initialization_with_default_initial_temperature(
    battery_pack,
):
    assert battery_pack.state.temperature == battery_pack.ambient_temperature


def test_battery_pack_initialization_with_custom_initial_temperature(
    battery_parameters,
    solver_parameters,
    battery_pack_parameters,
):
    battery_pack = BatteryPack(
        params=battery_parameters,
        solver=solver_parameters,
        battery_pack_params=battery_pack_parameters,
        max_energy=100_000.0,
        min_energy=10_000.0,
        initial_time=0.0,
        initial_soc=0.5,
        ambient_temperature=298.15,
        initial_temperature=303.15,
    )

    assert battery_pack.state.temperature == 303.15


@pytest.mark.parametrize("max_energy", [0.0, -1.0, np.inf, -np.inf, np.nan])
def test_battery_pack_invalid_max_energy(
    battery_parameters,
    solver_parameters,
    battery_pack_parameters,
    max_energy,
):
    with pytest.raises(ValueError, match="max_energy must be finite and > 0"):
        BatteryPack(
            params=battery_parameters,
            solver=solver_parameters,
            battery_pack_params=battery_pack_parameters,
            max_energy=max_energy,
            min_energy=0.0,
            initial_time=0.0,
            initial_soc=0.5,
            ambient_temperature=298.15,
        )


@pytest.mark.parametrize("min_energy", [-1.0, 100_000.0, 100_001.0, np.inf, -np.inf, np.nan])
def test_battery_pack_invalid_min_energy(
    battery_parameters,
    solver_parameters,
    battery_pack_parameters,
    min_energy,
):
    with pytest.raises(ValueError, match="min_energy must satisfy"):
        BatteryPack(
            params=battery_parameters,
            solver=solver_parameters,
            battery_pack_params=battery_pack_parameters,
            max_energy=100_000.0,
            min_energy=min_energy,
            initial_time=0.0,
            initial_soc=0.5,
            ambient_temperature=298.15,
        )


@pytest.mark.parametrize("initial_time", [-1.0, np.inf, -np.inf, np.nan])
def test_battery_pack_invalid_initial_time(
    battery_parameters,
    solver_parameters,
    battery_pack_parameters,
    initial_time,
):
    with pytest.raises(ValueError, match="initial_time must be finite and >= 0"):
        BatteryPack(
            params=battery_parameters,
            solver=solver_parameters,
            battery_pack_params=battery_pack_parameters,
            max_energy=100_000.0,
            min_energy=0.0,
            initial_time=initial_time,
            initial_soc=0.5,
            ambient_temperature=298.15,
        )


@pytest.mark.parametrize("initial_soc", [-0.01, 1.01, np.inf, -np.inf, np.nan])
def test_battery_pack_invalid_initial_soc(
    battery_parameters,
    solver_parameters,
    battery_pack_parameters,
    initial_soc,
):
    with pytest.raises(ValueError, match="initial_soc must be finite and between 0.0 and 1.0"):
        BatteryPack(
            params=battery_parameters,
            solver=solver_parameters,
            battery_pack_params=battery_pack_parameters,
            max_energy=100_000.0,
            min_energy=0.0,
            initial_time=0.0,
            initial_soc=initial_soc,
            ambient_temperature=298.15,
        )


def test_battery_pack_initial_energy_below_min_energy(
    battery_parameters,
    solver_parameters,
    battery_pack_parameters,
):
    with pytest.raises(ValueError, match="Initial energy is below min_energy"):
        BatteryPack(
            params=battery_parameters,
            solver=solver_parameters,
            battery_pack_params=battery_pack_parameters,
            max_energy=100_000.0,
            min_energy=40_000.0,
            initial_time=0.0,
            initial_soc=0.3,
            ambient_temperature=298.15,
        )


@pytest.mark.parametrize("ambient_temperature", [0.0, -1.0, np.inf, -np.inf, np.nan])
def test_battery_pack_invalid_ambient_temperature(
    battery_parameters,
    solver_parameters,
    battery_pack_parameters,
    ambient_temperature,
):
    with pytest.raises(ValueError, match="ambient_temperature must be finite and > 0"):
        BatteryPack(
            params=battery_parameters,
            solver=solver_parameters,
            battery_pack_params=battery_pack_parameters,
            max_energy=100_000.0,
            min_energy=0.0,
            initial_time=0.0,
            initial_soc=0.5,
            ambient_temperature=ambient_temperature,
        )


@pytest.mark.parametrize("initial_temperature", [0.0, -1.0, np.inf, -np.inf, np.nan])
def test_battery_pack_invalid_initial_temperature(
    battery_parameters,
    solver_parameters,
    battery_pack_parameters,
    initial_temperature,
):
    with pytest.raises(ValueError, match="initial_temperature must be finite and > 0",):
        BatteryPack(
            params=battery_parameters,
            solver=solver_parameters,
            battery_pack_params=battery_pack_parameters,
            max_energy=100_000.0,
            min_energy=0.0,
            initial_time=0.0,
            initial_soc=0.5,
            ambient_temperature=298.15,
            initial_temperature=initial_temperature,
        )


@pytest.mark.parametrize("time",[0.0, -1.0, np.inf, -np.inf, np.nan])
def test_battery_pack_step_invalid_time(battery_pack, time):
    with pytest.raises(ValueError, match="New time must be finite and greater than previous time."):
        battery_pack.step(time=time, power=1_000.0)


@pytest.mark.parametrize("power", [np.inf, -np.inf, np.nan])
def test_battery_pack_step_invalid_power(battery_pack, power):
    with pytest.raises(ValueError, match="power must be finite"):
        battery_pack.step(time=900.0, power=power)


def test_battery_pack_step_with_zero_power(battery_pack):
    initial_soc = battery_pack.state.soc

    result = battery_pack.step(time=900.0, power=0.0)

    assert result.requested_power == 0.0
    assert result.time == 900.0
    assert battery_pack.time == 900.0
    assert result.actual_power == pytest.approx(0.0, abs=1e-8)
    assert result.soc == pytest.approx(initial_soc)
    assert result.state_power_limited is False
    assert result.power_limit_reasons == ()


def test_battery_pack_step_returns_result_and_updates_state(battery_pack):
    initial_time = battery_pack.time
    initial_state = battery_pack.state.to_array().copy()

    result = battery_pack.step(time=900.0, power=1_000.0)

    assert isinstance(result, BatteryPackStepResult)
    assert result.time == 900.0
    assert result.requested_power == 1_000.0
    assert battery_pack.time == 900.0
    assert not np.array_equal(battery_pack.state.to_array(), initial_state)
    assert battery_pack.time > initial_time
    assert np.isfinite(result.actual_power)
    assert np.isfinite(result.battery_pack_voltage)
    assert np.isfinite(result.battery_pack_current)
    assert np.isfinite(result.soc)
    assert np.isfinite(result.battery_pack_remaining_capacity)
    assert np.isfinite(result.temperature)
    assert result.battery_pack_voltage > 0.0
    assert result.battery_pack_remaining_capacity >= 0.0
    assert result.temperature > 0.0
    assert 0.0 <= result.soc <= 1.1


def test_battery_pack_step_limits_charging_at_max_soc(
    battery_parameters,
    solver_parameters,
    battery_pack_parameters,
):
    battery_pack = BatteryPack(
        params=battery_parameters,
        solver=solver_parameters,
        battery_pack_params=battery_pack_parameters,
        max_energy=100_000.0,
        min_energy=0.0,
        initial_time=0.0,
        initial_soc=1.0,
        ambient_temperature=298.15,
    )

    result = battery_pack.step(time=900.0, power=1_000.0)

    assert result.soc <= 1.1
    assert result.state_power_limited
    assert "soc_limit" in result.power_limit_reasons


def test_battery_pack_step_limits_discharging_at_min_soc(
    battery_parameters,
    solver_parameters,
    battery_pack_parameters,
):
    battery_pack = BatteryPack(
        params=battery_parameters,
        solver=solver_parameters,
        battery_pack_params=battery_pack_parameters,
        max_energy=100_000.0,
        min_energy=20_000.0,
        initial_time=0.0,
        initial_soc=0.2,
        ambient_temperature=298.15,
    )

    result = battery_pack.step(time=900.0, power=-1_000.0)

    assert result.soc == pytest.approx(0.0)
    assert result.actual_power == pytest.approx(0.0)
    assert result.state_power_limited
    assert "soc_limit" in result.power_limit_reasons


def test_battery_pack_step_limits_excessive_charging_power(battery_pack):
    result = battery_pack.step(time=900.0, power=100_000.0)

    assert result.state_power_limited
    assert result.power_limit_reasons
    assert result.actual_power < result.requested_power
    assert result.soc <= 1.1


def test_battery_pack_step_with_discharging_power(battery_pack):
    result = battery_pack.step(time=900.0, power=-100.0)

    assert isinstance(result, BatteryPackStepResult)
    assert result.requested_power == -100.0
    assert result.actual_power < 0.0
    assert result.battery_pack_current < 0.0
    assert result.state_power_limited is False
    assert result.power_limit_reasons == ()


def test_battery_pack_step_raises_error_if_solver_fails(
    battery_pack,
    monkeypatch,
):
    import battery_pack_model.battery_pack as battery_pack_module
    from types import SimpleNamespace

    state_dimension = battery_pack.state.to_array().size

    def mock_solve_ivp(*args, **kwargs):
        return SimpleNamespace(
            success=False,
            message="Integration failed",
            y=np.empty((state_dimension, 0)),
        )

    monkeypatch.setattr(
        battery_pack_module,
        "solve_ivp",
        mock_solve_ivp,
    )

    with pytest.raises(RuntimeError, match="Integration failed"):
        battery_pack.step(time=900.0, power=100.0)


def test_battery_pack_state_is_unchanged_if_solver_fails(
    battery_pack,
    monkeypatch,
):
    import battery_pack_model.battery_pack as battery_pack_module
    from types import SimpleNamespace

    initial_time = battery_pack.time
    initial_state = battery_pack.state.to_array().copy()
    initial_reset_events = battery_pack.reset_events.copy()
    state_dimension = initial_state.size

    def mock_solve_ivp(*args, **kwargs):
        return SimpleNamespace(
            success=False,
            message="Integration failed",
            y=np.empty((state_dimension, 0)),
        )

    monkeypatch.setattr(battery_pack_module, "solve_ivp", mock_solve_ivp)

    with pytest.raises(RuntimeError, match="Integration failed"):
        battery_pack.step(time=900.0, power=100.0)

    assert battery_pack.time == initial_time
    np.testing.assert_array_equal(battery_pack.state.to_array(), initial_state)
    assert battery_pack.reset_events == initial_reset_events


def test_battery_pack_step_raises_error_if_solver_returns_empty_solution(
    battery_pack,
    monkeypatch,
):
    import battery_pack_model.battery_pack as battery_pack_module
    from types import SimpleNamespace

    state_dimension = battery_pack.state.to_array().size

    def mock_solve_ivp(*args, **kwargs):
        return SimpleNamespace(
            success=True,
            message="The solver returned no solution.",
            y=np.empty((state_dimension, 0)),
        )

    monkeypatch.setattr(
        battery_pack_module,
        "solve_ivp",
        mock_solve_ivp,
    )

    with pytest.raises(RuntimeError):
        battery_pack.step(time=900.0, power=100.0)