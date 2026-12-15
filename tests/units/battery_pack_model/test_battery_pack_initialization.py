import numpy as np
import pytest

from battery_model.battery_parameters import BatteryParameters
from battery_pack_model.battery_pack_initialization import calculate_battery_pack_parameters, initialize_battery_packs
from battery_pack_model.battery_pack import BatteryPack
from battery_pack_model.battery_pack_input import BatteryPackInput
from battery_model.solver_parameters import SolverParameters

def test_calculate_battery_pack_parameters():
    params = BatteryParameters()

    result = calculate_battery_pack_parameters(
        energy=100_000.0,
        nominal_voltage=1300.0,
        params=params,
    )

    expected_series = max(1, round(1300.0 / params.nominal_voltage))
    energy_per_string = expected_series * params.nominal_voltage * params.nominal_capacity
    expected_parallel = -(-100_000.0 // energy_per_string)

    assert result.num_batteries_series == expected_series
    assert result.num_batteries_parallel == expected_parallel


def test_calculate_battery_pack_parameters_rounds_parallel_count_up():
    params = BatteryParameters()

    energy_per_string = params.nominal_voltage * params.nominal_capacity

    result = calculate_battery_pack_parameters(
        energy=energy_per_string * 2.1,
        nominal_voltage=params.nominal_voltage,
        params=params,
    )

    assert result.num_batteries_series == 1
    assert result.num_batteries_parallel == 3


def test_calculate_battery_pack_parameters_uses_at_least_one_battery_in_series():
    params = BatteryParameters()

    result = calculate_battery_pack_parameters(
        energy=10_000.0,
        nominal_voltage=params.nominal_voltage * 0.1,
        params=params,
    )

    assert result.num_batteries_series == 1


@pytest.mark.parametrize(
    ("energy", "nominal_voltage"),
    [
        (0.0, 1300.0),
        (-1.0, 1300.0),
        (float("inf"), 1300.0),
        (float("nan"), 1300.0),
        (100_000.0, 0.0),
        (100_000.0, -1.0),
        (100_000.0, float("inf")),
        (100_000.0, float("nan")),
    ],
)
def test_calculate_battery_pack_parameters_rejects_invalid_target_values(
    energy, nominal_voltage
):
    params = BatteryParameters()

    with pytest.raises(ValueError):
        calculate_battery_pack_parameters(
            energy=energy,
            nominal_voltage=nominal_voltage,
            params=params,
        )


@pytest.mark.parametrize(
    ("attribute", "value"),
    [
        ("nominal_voltage", 0.0),
        ("nominal_voltage", -1.0),
        ("nominal_voltage", float("inf")),
        ("nominal_capacity", 0.0),
        ("nominal_capacity", -1.0),
        ("nominal_capacity", float("nan")),
    ],
)
def test_calculate_battery_pack_parameters_rejects_invalid_battery_parameters(
    attribute, value
):
    params = BatteryParameters()
    setattr(params, attribute, value)

    with pytest.raises(ValueError):
        calculate_battery_pack_parameters(
            energy=100_000.0,
            nominal_voltage=1300.0,
            params=params,
        )


def test_initialize_battery_packs():
    params = BatteryParameters()
    solver = SolverParameters(absolute_tolerances=np.ones(9, dtype=float) * 1e-6)

    data = BatteryPackInput(
        storage_index=0,
        bus=0,
        in_service=True,
        min_power=0.0,
        max_power=100_000.0,
        apparent_power=100_000.0,
        reactive_power=0.0,
        min_reactive_power=0.0,
        max_reactive_power=0.0,
        max_energy=100_000.0,
        min_energy=10_000.0,
        nominal_voltage=1300.0,
        initial_soc=0.5,
        ambient_temperature=298.15,
        initial_temperature=298.15,
    )

    result = initialize_battery_packs(
        inputs={0: data},
        params=params,
        solver=solver,
    )

    assert list(result) == [0]
    assert isinstance(result[0], BatteryPack)


def test_initialize_battery_packs_with_multiple_inputs():
    params = BatteryParameters()
    solver = SolverParameters(absolute_tolerances=np.ones(9, dtype=float) * 1e-6)

    inputs = {
        index: BatteryPackInput(
            storage_index=index,
            bus=index,
            in_service=True,
            min_power=0.0,
            max_power=100_000.0,
            apparent_power=100_000.0,
            reactive_power=0.0,
            min_reactive_power=0.0,
            max_reactive_power=0.0,
            max_energy=100_000.0,
            min_energy=10_000.0,
            nominal_voltage=1300.0,
            initial_soc=0.5,
            ambient_temperature=298.15,
            initial_temperature=298.15,
        )
        for index in (0, 1)
    }

    result = initialize_battery_packs(
        inputs=inputs,
        params=params,
        solver=solver,
    )

    assert list(result) == [0, 1]
    assert all(isinstance(pack, BatteryPack) for pack in result.values())


@pytest.mark.parametrize("initial_time", [-1.0, float("inf"), float("-inf"), float("nan")])
def test_initialize_battery_packs_rejects_invalid_initial_time(initial_time):
    params = BatteryParameters()
    solver = SolverParameters(absolute_tolerances=np.ones(9, dtype=float) * 1e-6)

    with pytest.raises(ValueError, match="initial_time"):
        initialize_battery_packs(
            inputs={},
            params=params,
            solver=solver,
            initial_time=initial_time,
        )


def test_initialize_battery_packs_rejects_mismatched_storage_index():
    params = BatteryParameters()
    solver = SolverParameters(absolute_tolerances=np.ones(9, dtype=float) * 1e-6)

    data = BatteryPackInput(
        storage_index=1,
        bus=0,
        in_service=True,
        min_power=0.0,
        max_power=100_000.0,
        apparent_power=100_000.0,
        reactive_power=0.0,
        min_reactive_power=0.0,
        max_reactive_power=0.0,
        max_energy=100_000.0,
        min_energy=10_000.0,
        nominal_voltage=1300.0,
        initial_soc=0.5,
        ambient_temperature=298.15,
        initial_temperature=298.15,
    )

    with pytest.raises(ValueError, match="does not match"):
        initialize_battery_packs(
            inputs={0: data},
            params=params,
            solver=solver,
        )


def test_initialize_battery_packs_passes_initial_time():
    params = BatteryParameters()
    solver = SolverParameters(absolute_tolerances=np.ones(9, dtype=float) * 1e-6)

    data = BatteryPackInput(
        storage_index=0,
        bus=0,
        in_service=True,
        min_power=0.0,
        max_power=100_000.0,
        apparent_power=100_000.0,
        reactive_power=0.0,
        min_reactive_power=0.0,
        max_reactive_power=0.0,
        max_energy=100_000.0,
        min_energy=10_000.0,
        nominal_voltage=1300.0,
        initial_soc=0.5,
        ambient_temperature=298.15,
        initial_temperature=298.15,
    )

    result = initialize_battery_packs(
        inputs={0: data},
        params=params,
        solver=solver,
        initial_time=123.0,
    )

    assert result[0].time == 123.0


def test_initialize_battery_packs_uses_default_initial_time():
    params = BatteryParameters()
    solver = SolverParameters(absolute_tolerances=np.ones(9, dtype=float) * 1e-6)

    data = BatteryPackInput(
        storage_index=0,
        bus=0,
        in_service=True,
        min_power=0.0,
        max_power=100_000.0,
        apparent_power=100_000.0,
        reactive_power=0.0,
        min_reactive_power=0.0,
        max_reactive_power=0.0,
        max_energy=100_000.0,
        min_energy=10_000.0,
        nominal_voltage=1300.0,
        initial_soc=0.5,
        ambient_temperature=298.15,
        initial_temperature=298.15,
    )

    result = initialize_battery_packs(
        inputs={0: data},
        params=params,
        solver=solver,
    )

    assert result[0].time == 0.0


def test_initialize_battery_packs_passes_energy_and_soc_parameters():
    params = BatteryParameters()
    solver = SolverParameters(absolute_tolerances=np.ones(9, dtype=float) * 1e-6)

    data = BatteryPackInput(
        storage_index=0,
        bus=0,
        in_service=True,
        min_power=0.0,
        max_power=100_000.0,
        apparent_power=100_000.0,
        reactive_power=0.0,
        min_reactive_power=0.0,
        max_reactive_power=0.0,
        max_energy=100_000.0,
        min_energy=10_000.0,
        nominal_voltage=1300.0,
        initial_soc=0.6,
        ambient_temperature=298.15,
        initial_temperature=298.15,
    )

    result = initialize_battery_packs(
        inputs={0: data},
        params=params,
        solver=solver,
    )

    pack = result[0]

    assert pack.max_energy == 100_000.0
    assert pack.min_energy == 10_000.0
    assert pack.state.soc == 0.6


def test_initialize_battery_packs_passes_temperature_parameters():
    params = BatteryParameters()
    solver = SolverParameters(absolute_tolerances=np.ones(9, dtype=float) * 1e-6)

    data = BatteryPackInput(
        storage_index=0,
        bus=0,
        in_service=True,
        min_power=0.0,
        max_power=100_000.0,
        apparent_power=100_000.0,
        reactive_power=0.0,
        min_reactive_power=0.0,
        max_reactive_power=0.0,
        max_energy=100_000.0,
        min_energy=10_000.0,
        nominal_voltage=1300.0,
        initial_soc=0.5,
        ambient_temperature=293.15,
        initial_temperature=303.15,
    )

    result = initialize_battery_packs(
        inputs={0: data},
        params=params,
        solver=solver,
    )

    pack = result[0]

    assert pack.ambient_temperature == 293.15
    assert pack.state.temperature == 303.15


def test_initialize_battery_packs_uses_ambient_temperature_if_initial_temperature_is_none():
    params = BatteryParameters()
    solver = SolverParameters(absolute_tolerances=np.ones(9, dtype=float) * 1e-6)

    data = BatteryPackInput(
        storage_index=0,
        bus=0,
        in_service=True,
        min_power=0.0,
        max_power=100_000.0,
        apparent_power=100_000.0,
        reactive_power=0.0,
        min_reactive_power=0.0,
        max_reactive_power=0.0,
        max_energy=100_000.0,
        min_energy=10_000.0,
        nominal_voltage=1300.0,
        initial_soc=0.5,
        ambient_temperature=293.15,
        initial_temperature=None,
    )

    result = initialize_battery_packs(
        inputs={0: data},
        params=params,
        solver=solver,
    )

    assert result[0].state.temperature == 293.15


def test_initialize_battery_packs_initializes_out_of_service_storage():
    params = BatteryParameters()
    solver = SolverParameters(absolute_tolerances=np.ones(9, dtype=float) * 1e-6)

    data = BatteryPackInput(
        storage_index=0,
        bus=0,
        in_service=False,
        min_power=0.0,
        max_power=100_000.0,
        apparent_power=100_000.0,
        reactive_power=0.0,
        min_reactive_power=0.0,
        max_reactive_power=0.0,
        max_energy=100_000.0,
        min_energy=10_000.0,
        nominal_voltage=1300.0,
        initial_soc=0.5,
        ambient_temperature=298.15,
        initial_temperature=298.15,
    )

    result = initialize_battery_packs(
        inputs={0: data},
        params=params,
        solver=solver,
    )

    assert 0 in result
    assert isinstance(result[0], BatteryPack)


def test_initialize_battery_packs_with_empty_inputs():
    result = initialize_battery_packs(
        inputs={},
        params=BatteryParameters(),
        solver=SolverParameters(absolute_tolerances=np.ones(9, dtype=float) * 1e-6),
    )

    assert result == {}