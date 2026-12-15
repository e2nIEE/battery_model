import gc
import numpy as np
import pandapower as pp
import pandas as pd
import pytest
from typing import Sequence, cast

from battery_model.battery_parameters import BatteryParameters
from battery_model.solver_parameters import SolverParameters, create_absolute_tolerances
from battery_pack_model.battery_pack_config import battery_pack_configs
import battery_pack_model.battery_pack_coupling as coupling_module
from battery_pack_model.battery_pack_coupling import (BatteryPackCoupling, StorageSimulator, simulate_storage_from_net,
                                                      simulate_storage_from_excel)


@pytest.fixture
def battery_parameters():
    return BatteryParameters()


@pytest.fixture
def solver_parameters(battery_parameters):
    return SolverParameters(absolute_tolerances=create_absolute_tolerances(battery_parameters.num_sei_segments))


@pytest.fixture
def network():
    storage_index = next(iter(battery_pack_configs))

    net = pp.create_empty_network()
    bus = pp.create_bus(net, vn_kv=0.4)
    pp.create_ext_grid(net, bus=bus)

    pp.create_storage(
        net,
        bus=bus,
        p_mw=0.005,
        max_e_mwh=0.05,
        min_e_mwh=0.0,
        max_p_mw=0.01,
        min_p_mw=-0.01,
        soc_percent=50.0,
        in_service=True,
        index=storage_index,
    )

    return net, storage_index


def test_battery_pack_coupling_initialization(
    network,
    battery_parameters,
    solver_parameters,
):
    net, storage_index = network

    coupling = BatteryPackCoupling(
        net=net,
        params=battery_parameters,
        solver=solver_parameters,
        configs=battery_pack_configs,
    )

    assert coupling.net is net
    assert coupling.current_time == 0.0
    assert coupling.time_step == 900.0
    assert storage_index in coupling.battery_packs
    assert coupling.inputs[storage_index].in_service


@pytest.mark.parametrize("time_step", [0.0, -1.0, float("inf"), float("nan")])
def test_battery_pack_coupling_rejects_invalid_time_step(
    network,
    battery_parameters,
    solver_parameters,
    time_step,
):
    net, _ = network

    with pytest.raises(ValueError):
        BatteryPackCoupling(
            net=net,
            params=battery_parameters,
            solver=solver_parameters,
            configs=battery_pack_configs,
            time_step=time_step,
        )


@pytest.mark.parametrize("initial_time", [-1.0, float("inf"), float("nan")])
def test_battery_pack_coupling_rejects_invalid_initial_time(
    network,
    battery_parameters,
    solver_parameters,
    initial_time,
):
    net, _ = network

    with pytest.raises(ValueError):
        BatteryPackCoupling(
            net=net,
            params=battery_parameters,
            solver=solver_parameters,
            configs=battery_pack_configs,
            initial_time=initial_time,
        )


def test_battery_pack_coupling_simulate_step(
    network,
    battery_parameters,
    solver_parameters,
):
    net, storage_index = network

    coupling = BatteryPackCoupling(
        net=net,
        params=battery_parameters,
        solver=solver_parameters,
        configs=battery_pack_configs,
    )

    results = coupling.simulate_step_with_results({storage_index: 1000.0})

    result = results[storage_index]

    assert coupling.current_time == 900.0
    assert result.time == 900.0
    assert net.storage.at[storage_index, "p_mw"] == pytest.approx(result.actual_power / 1e6)
    assert net.storage.at[storage_index, "soc_percent"] == pytest.approx(result.soc * 100)
    assert net.storage.at[storage_index, "remaining_capacity"] == pytest.approx(result.battery_pack_remaining_capacity)


def test_battery_pack_coupling_limits_external_power(
    network,
    battery_parameters,
    solver_parameters,
):
    net, storage_index = network

    coupling = BatteryPackCoupling(
        net=net,
        params=battery_parameters,
        solver=solver_parameters,
        configs=battery_pack_configs,
    )

    requested_power = 20_000.0

    result = coupling.simulate_step_with_results({storage_index: requested_power})[storage_index]

    assert result.requested_power == requested_power
    assert result.externally_power_limited
    assert "max_power" in result.power_limit_reasons
    assert result.actual_power <= 10_000.0


def test_battery_pack_coupling_rejects_missing_power_setpoint(
    network,
    battery_parameters,
    solver_parameters,
):
    net, storage_index = network

    coupling = BatteryPackCoupling(
        net=net,
        params=battery_parameters,
        solver=solver_parameters,
        configs=battery_pack_configs,
    )

    with pytest.raises(ValueError, match="Missing power setpoints"):
        coupling.simulate_step_with_results({})


@pytest.mark.parametrize("power", [True, "1000", float("inf"), float("nan")])
def test_battery_pack_coupling_rejects_invalid_power_setpoint(
    network,
    battery_parameters,
    solver_parameters,
    power,
):
    net, storage_index = network

    coupling = BatteryPackCoupling(
        net=net,
        params=battery_parameters,
        solver=solver_parameters,
        configs=battery_pack_configs,
    )

    with pytest.raises(ValueError, match="must be a finite number"):
        coupling.simulate_step_with_results(cast(dict[int, float], {storage_index: power}))


def test_battery_pack_coupling_rejects_unknown_storage_index(
    network,
    battery_parameters,
    solver_parameters,
):
    net, storage_index = network

    coupling = BatteryPackCoupling(
        net=net,
        params=battery_parameters,
        solver=solver_parameters,
        configs=battery_pack_configs,
    )

    unknown_index = int(net.storage.index.max()) + 1

    with pytest.raises(ValueError, match="No battery pack initialized"):
        coupling.simulate_step_with_results({unknown_index: 1000.0})


def test_battery_pack_coupling_skips_inactive_storage(
    network,
    battery_parameters,
    solver_parameters,
):
    net, storage_index = network
    net.storage.at[storage_index, "in_service"] = False

    coupling = BatteryPackCoupling(
        net=net,
        params=battery_parameters,
        solver=solver_parameters,
        configs=battery_pack_configs,
    )

    initial_time = coupling.current_time
    initial_power = net.storage.at[storage_index, "p_mw"]

    results = coupling.simulate_step_with_results({})

    assert results == {}
    assert coupling.current_time == initial_time + coupling.time_step
    assert net.storage.at[storage_index, "p_mw"] == initial_power


def test_battery_pack_coupling_simulate_profile(
    network,
    battery_parameters,
    solver_parameters,
):
    net, storage_index = network

    coupling = BatteryPackCoupling(
        net=net,
        params=battery_parameters,
        solver=solver_parameters,
        configs=battery_pack_configs,
    )

    results = coupling.simulate_profile_with_results({storage_index: [1000.0, 2000.0, 1000.0]})

    assert len(results) == 3
    assert all(storage_index in step_results for step_results in results)
    assert [step_results[storage_index].time for step_results in results] == [900.0, 1800.0, 2700.0]
    assert coupling.current_time == 2700.0


def test_battery_pack_coupling_rejects_empty_power_profile(
    network,
    battery_parameters,
    solver_parameters,
):
    net, storage_index = network

    coupling = BatteryPackCoupling(
        net=net,
        params=battery_parameters,
        solver=solver_parameters,
        configs=battery_pack_configs,
    )

    with pytest.raises(ValueError, match="must not be empty"):
        coupling.simulate_profile_with_results(
            {storage_index: []}
        )


def test_battery_pack_coupling_rejects_different_profile_lengths(
    network,
    battery_parameters,
    solver_parameters,
):
    net, storage_index = network
    second_index = int(storage_index) + 1

    # second storage
    pp.create_storage(
        net,
        bus=int(net.storage.at[storage_index, "bus"]),
        p_mw=0.0,
        max_e_mwh=0.05,
        min_e_mwh=0.0,
        soc_percent=50.0,
        in_service=True,
        index=second_index,
    )

    configs = {storage_index: battery_pack_configs[storage_index], second_index: battery_pack_configs[storage_index]}

    coupling = BatteryPackCoupling(
        net=net,
        params=battery_parameters,
        solver=solver_parameters,
        configs=configs,
    )

    with pytest.raises(ValueError, match="same length"):
        coupling.simulate_profile_with_results({storage_index: [1000.0, 2000.0], second_index: [1000.0]})


@pytest.mark.parametrize("power", [True, np.bool_(True), "1000", float("inf"), float("nan")])
def test_battery_pack_coupling_rejects_invalid_profile_values(
    network,
    battery_parameters,
    solver_parameters,
    power,
):
    net, storage_index = network

    coupling = BatteryPackCoupling(
        net=net,
        params=battery_parameters,
        solver=solver_parameters,
        configs=battery_pack_configs,
    )

    with pytest.raises(ValueError, match="Invalid power value"):
        coupling.simulate_profile_with_results(
            cast(
                dict[int, Sequence[float]],
                cast(object, {storage_index: [power]}),
            )
        )


def test_battery_pack_coupling_raises_if_network_is_deleted(
    battery_parameters,
    solver_parameters,
):
    storage_index = next(iter(battery_pack_configs))

    net = pp.create_empty_network()
    bus = pp.create_bus(net, vn_kv=0.4)
    pp.create_ext_grid(net, bus=bus)

    pp.create_storage(
        net,
        bus=bus,
        p_mw=0.005,
        max_e_mwh=0.05,
        min_e_mwh=0.0,
        max_p_mw=0.01,
        min_p_mw=-0.01,
        soc_percent=50.0,
        in_service=True,
        index=storage_index,
    )

    coupling = BatteryPackCoupling(
        net=net,
        params=battery_parameters,
        solver=solver_parameters,
        configs=battery_pack_configs,
    )

    del net
    gc.collect()

    with pytest.raises(RuntimeError, match="network no longer exists"):
        _ = coupling.net


def test_battery_pack_coupling_uses_power_setpoint_from_network(
    network,
    battery_parameters,
    solver_parameters,
):
    net, storage_index = network
    requested_power = 2000.0
    net.storage.at[storage_index, "p_mw"] = requested_power / 1e6

    coupling = BatteryPackCoupling(
        net=net,
        params=battery_parameters,
        solver=solver_parameters,
        configs=battery_pack_configs,
    )

    results = coupling.simulate_step_with_results()

    assert results[storage_index].requested_power == pytest.approx(requested_power)


def test_battery_pack_coupling_rejects_unknown_storage_index_in_profile(
    network,
    battery_parameters,
    solver_parameters,
):
    net, _ = network

    coupling = BatteryPackCoupling(
        net=net,
        params=battery_parameters,
        solver=solver_parameters,
        configs=battery_pack_configs,
    )

    unknown_index = int(net.storage.index.max()) + 1

    with pytest.raises(ValueError, match="No battery pack initialized"):
        coupling.simulate_profile_with_results({unknown_index: [1000.0]})


def test_battery_pack_coupling_rejects_missing_profile(
    network,
    battery_parameters,
    solver_parameters,
):
    net, _ = network

    coupling = BatteryPackCoupling(
        net=net,
        params=battery_parameters,
        solver=solver_parameters,
        configs=battery_pack_configs,
    )

    with pytest.raises(ValueError, match="Missing power profiles"):
        coupling.simulate_profile_with_results({})


def test_storage_simulator_initialization(
    network
):
    net, storage_index = network

    simulator = StorageSimulator(
        net=net,
        configs=battery_pack_configs,
        time_step=600.0,
    )

    assert simulator.net is net
    assert simulator.coupling.net is net
    assert simulator.coupling.time_step == 600.0
    assert storage_index in simulator.coupling.battery_packs


def test_storage_simulator_simulate_step(network):
    net, storage_index = network

    simulator = StorageSimulator(
        net=net,
        configs=battery_pack_configs,
        time_step=600.0,
    )

    result = simulator.simulate_step({storage_index: 1000.0})

    assert result is net
    assert simulator.coupling.current_time == 600.0


def test_storage_simulator_simulate_profile(network):
    net, storage_index = network

    simulator = StorageSimulator(
        net=net,
        configs=battery_pack_configs,
        time_step=600.0,
    )

    result = simulator.simulate_profile({storage_index: [1000.0, 2000.0]})

    assert result is net
    assert simulator.coupling.current_time == 1200.0


@pytest.mark.parametrize("time_step", [0.0, -1.0, float("inf"), float("nan")])
def test_storage_simulator_rejects_invalid_time_step(network, time_step):
    net, _ = network

    with pytest.raises(ValueError):
        StorageSimulator(
            net=net,
            configs=battery_pack_configs,
            time_step=time_step,
        )


def test_simulate_storage_from_net_reuses_simulator(
    network
):
    net, storage_index = network

    result = simulate_storage_from_net(net, time_step=600.0)

    assert result is net

    result = simulate_storage_from_net(net)

    assert result is net


def test_simulate_storage_from_net_rejects_changed_time_step(
    network
):
    net, _ = network

    simulate_storage_from_net(net, time_step=600.0)

    with pytest.raises(ValueError, match="time_step cannot be changed"):
        simulate_storage_from_net(net, time_step=900.0)


def test_simulate_storage_from_excel(
    network,
    tmp_path,
    monkeypatch,
):
    net, storage_index = network

    excel_path = tmp_path / "input.xlsx"
    output_dir = tmp_path / "results"

    profile = pd.DataFrame({str(storage_index): [0.001, 0.002]}, index=pd.Index([0, 1]))
    profile.to_excel(excel_path)

    monkeypatch.setattr(
        coupling_module,
        "RESULTS_PACK_DIR",
        output_dir,
    )

    result = simulate_storage_from_excel(
        net=net,
        excel_path=excel_path,
        time_step=600.0,
    )

    assert result is not net
    assert result.storage.index.equals(net.storage.index)
    assert (output_dir / "battery_pack_results.xlsx").exists()


@pytest.mark.parametrize("profile", [pd.DataFrame(index=pd.Index([0, 1])), pd.DataFrame({"0": []})])
def test_simulate_storage_from_excel_rejects_empty_profile(
    network,
    tmp_path,
    profile,
):
    net, _ = network
    excel_path = tmp_path / "empty.xlsx"
    profile.to_excel(excel_path)

    with pytest.raises(ValueError):
        simulate_storage_from_excel(net=net, excel_path=excel_path)


def test_simulate_storage_from_excel_rejects_unknown_storage_index(
    network,
    tmp_path,
):
    net, _ = network
    excel_path = tmp_path / "unknown_storage.xlsx"

    profile = pd.DataFrame({"999": [0.001]}, index=pd.Index([0]))
    profile.to_excel(excel_path)

    with pytest.raises(ValueError, match="does not exist"):
        simulate_storage_from_excel(net=net, excel_path=excel_path)


@pytest.mark.parametrize("power", ["invalid", float("inf"), float("nan")])
def test_simulate_storage_from_excel_rejects_invalid_power(
    network,
    tmp_path,
    power,
):
    net, storage_index = network
    excel_path = tmp_path / "invalid_power.xlsx"

    profile = pd.DataFrame({str(storage_index): [power]}, index=pd.Index([0]))
    profile.to_excel(excel_path)

    with pytest.raises(ValueError):
        simulate_storage_from_excel(net=net, excel_path=excel_path)


@pytest.mark.parametrize("time_step", [0.0, -1.0, float("inf"), float("nan")])
def test_simulate_storage_from_excel_rejects_invalid_time_step(
    network,
    tmp_path,
    time_step,
):
    net, storage_index = network
    excel_path = tmp_path / "input.xlsx"

    profile = pd.DataFrame({str(storage_index): [0.001]}, index=pd.Index([0]))
    profile.to_excel(excel_path)

    with pytest.raises(ValueError):
        simulate_storage_from_excel(net=net, excel_path=excel_path, time_step=time_step,)


def test_simulate_storage_from_excel_rejects_duplicate_storage_indices(
    network,
    tmp_path,
):
    net, storage_index = network
    excel_path = tmp_path / "duplicate_indices.xlsx"

    profile = pd.DataFrame({str(storage_index): [0.001], storage_index: [0.002]}, index=pd.Index([0]))
    profile.to_excel(excel_path)

    with pytest.raises(ValueError, match="Duplicate storage column for index"):
        simulate_storage_from_excel(net=net, excel_path=excel_path)


def test_simulate_storage_from_excel_rejects_inactive_storage(
    network,
    tmp_path,
):
    net, storage_index = network
    net.storage.at[storage_index, "in_service"] = False

    excel_path = tmp_path / "inactive_storage.xlsx"

    profile = pd.DataFrame({str(storage_index): [0.001]}, index=pd.Index([0]))
    profile.to_excel(excel_path)

    with pytest.raises(ValueError, match="is not in service"):
        simulate_storage_from_excel(net=net, excel_path=excel_path)