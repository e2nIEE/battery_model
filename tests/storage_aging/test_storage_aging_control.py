"""Tests of the StorageAgingController. They only depend on pandapower and use a small synthetic network."""

import copy
import logging

import numpy as np
import pandapower as pp
import pandas as pd
import pytest
from pandapower.control import ConstControl
from pandapower.control.basic_controller import Controller
from pandapower.timeseries import DFData, OutputWriter, run_timeseries

from storage_aging import StorageAgingController

PARAMETERS = {"soh_eol": 0.8, "cycle_life": 100.0, "calendar_life_years": 2.0}
LOG_ALL = [("res_storage", "p_mw"), ("storage", "max_e_mwh"), ("storage", "soh_percent")]


def _expected_loss(throughput_mwh, duration_h, e_mwh=1.0):
    return 0.2 * throughput_mwh / (2 * e_mwh) / 100.0, 0.2 * duration_h / (2.0 * 8760.0)


def _net(powers, load=None, recycle=False):
    """External grid, one line and one storage per power profile at the same bus."""
    net = pp.create_empty_network()
    b0, b1 = pp.create_bus(net, 20.0), pp.create_bus(net, 20.0)
    pp.create_ext_grid(net, b0)
    pp.create_line(net, b0, b1, 1.0, "NA2XS2Y 1x95 RM/25 12/20 kV")
    storages = [pp.create_storage(net, b1, 0.0, max_e_mwh=1.0, soc_percent=50.0) for _ in powers]
    data = pd.DataFrame(dict(zip(storages, powers)))
    ConstControl(net, "storage", "p_mw", storages, profile_name=storages, data_source=DFData(data), recycle=recycle)
    if load is not None:
        pp.create_load(net, b1, 0.0)
        ConstControl(net, "load", "p_mw", [0], profile_name=[0], data_source=DFData(pd.DataFrame({0: load})))
    return net


def _run(net, num_steps, log_variables=None, **kwargs):
    writer = OutputWriter(net, range(num_steps), output_path=None, log_variables=list(log_variables or LOG_ALL))
    run_timeseries(net, range(num_steps), verbose=False, **kwargs)
    return writer.output


def test_initialization_writes_state():
    net = _net([[0.0]])
    controller = StorageAgingController(net, 0, **PARAMETERS, initial_soh=0.9)
    assert controller.nominal_e_mwh == 1.0
    assert net.storage.at[0, "max_e_mwh"] == pytest.approx(0.9)
    assert net.storage.at[0, "soh_percent"] == pytest.approx(90.0)
    assert net.storage.at[0, "equivalent_full_cycles"] == 0.0


def test_nominal_capacity_of_aged_storage():
    net = _net([[0.0]])
    net.storage.at[0, "max_e_mwh"] = 0.9
    StorageAgingController(net, 0, **PARAMETERS, initial_soh=0.9, nominal_e_mwh=1.0)
    assert net.storage.at[0, "max_e_mwh"] == pytest.approx(0.9)


@pytest.mark.parametrize(
    "parameters",
    [
        {"storage_index": 5},
        {"soh_eol": 1.0},
        {"soh_eol": -0.1},
        {"cycle_life": 0.0},
        {"cycle_life": np.nan},
        {"calendar_life_years": -1.0},
        {"update_interval_days": 0.0},
        {"time_step_h": -0.25},
        {"time_step_h": np.inf},
        {"initial_soh": 0.0},
        {"initial_soh": 1.5},
        {"nominal_e_mwh": 0.0},
    ],
)
def test_invalid_parameters(parameters):
    net = _net([[0.0]])
    with pytest.raises(ValueError):
        StorageAgingController(net, **({"storage_index": 0} | PARAMETERS | parameters))
    assert len(net.controller) == 1
    assert "soh_percent" not in net.storage


def test_missing_capacity():
    net = _net([[0.0]])
    net.storage.at[0, "max_e_mwh"] = np.nan
    with pytest.raises(ValueError, match="nominal_e_mwh"):
        StorageAgingController(net, 0, **PARAMETERS)


def test_one_full_cycle():
    # 1 MWh is charged and discharged: one full cycle, so 1 / cycle_life of the loss until end of life
    net = _net([[1.0] * 4 + [-1.0] * 4])
    controller = StorageAgingController(net, 0, 0.8, cycle_life=100.0, calendar_life_years=np.inf)
    _run(net, 8)
    controller.apply_aging(net)
    assert controller.equivalent_full_cycles == pytest.approx(1.0)
    assert controller.soh == pytest.approx(1.0 - 0.2 / 100.0)


@pytest.mark.parametrize("time_step_h", [0.25, 1.0])
def test_calendar_aging_and_time_step_duration(time_step_h):
    net = _net([[0.0] * 24])
    controller = StorageAgingController(net, 0, **PARAMETERS, time_step_h=time_step_h)
    _run(net, 24)
    controller.apply_aging(net)
    assert controller.cycle_aging == 0.0
    assert controller.calendar_aging == pytest.approx(0.2 * 24 * time_step_h / (2.0 * 8760.0))


def test_end_of_life_after_calendar_life():
    net = _net([[0.0]])
    controller = StorageAgingController(net, 0, **PARAMETERS)
    assert sum(controller.calculate_soh_loss(0.0, 2.0 * 8760.0)) == pytest.approx(0.2)
    assert sum(controller.calculate_soh_loss(2.0 * 100.0, 0.0)) == pytest.approx(0.2)


def test_capacity_changes_only_after_completed_interval():
    net = _net([[0.5] * 200])
    controller = StorageAgingController(net, 0, **PARAMETERS, update_interval_days=1.0)
    capacity = _run(net, 200)["storage.max_e_mwh"][0]
    loss_per_day = sum(_expected_loss(12.0, 24.0))
    assert (capacity.loc[:95] == 1.0).all()
    assert capacity.loc[96:191].to_numpy() == pytest.approx(1.0 - loss_per_day)
    assert capacity.loc[192:].to_numpy() == pytest.approx(1.0 - 2 * loss_per_day)

    controller.apply_aging(net)
    soh = controller.soh
    assert soh == pytest.approx(1.0 - sum(_expected_loss(25.0, 50.0)))
    controller.apply_aging(net)
    assert controller.soh == soh
    assert net.storage.at[0, "soc_percent"] == 50.0


def test_multiple_storages_age_independently():
    net = _net([[0.4] * 8, [-0.8] * 8])
    controllers = [StorageAgingController(net, i, **PARAMETERS) for i in net.storage.index]
    _run(net, 8)
    for controller, throughput in zip(controllers, (0.8, 1.6)):
        controller.apply_aging(net)
        assert controller.cycle_aging == pytest.approx(_expected_loss(throughput, 2.0)[0])


@pytest.mark.parametrize("log_variables, results_updated", [([("res_bus", "vm_pu")], False), (LOG_ALL, True)])
def test_recycle_without_storage_results(log_variables, results_updated):
    # If only voltages are logged, pandapower keeps the values of the first time step in net.res_storage.
    net = _net([[0.0] + [0.5] * 8], recycle={"trafo": False, "gen": False, "bus_pq": True})
    controller = StorageAgingController(net, 0, **PARAMETERS)
    _run(net, 9, log_variables)
    assert (net.res_storage.at[0, "p_mw"] == 0.5) == results_updated
    assert controller.interval_throughput_mwh == pytest.approx(1.0)


def test_scaling_is_considered():
    net = _net([[0.5] * 8])
    net.storage.at[0, "scaling"] = 0.5
    controller = StorageAgingController(net, 0, **PARAMETERS)
    p_mw = _run(net, 8)["res_storage.p_mw"][0]
    assert controller.interval_throughput_mwh == pytest.approx(p_mw.abs().sum() * 0.25) == pytest.approx(0.5)


@pytest.mark.parametrize("case", ["storage", "bus", "isolated"])
def test_unsupplied_storage_only_ages_by_time(case):
    net = _net([[0.5] * 8])
    if case == "isolated":
        net.line.at[0, "in_service"] = False
    else:
        net[case].at[0 if case == "storage" else 1, "in_service"] = False
    controller = StorageAgingController(net, 0, **PARAMETERS)
    _run(net, 8)
    assert controller.interval_throughput_mwh == 0.0
    assert controller.interval_h == 2.0


def test_controller_out_of_service():
    net = _net([[0.5] * 8])
    controller = StorageAgingController(net, 0, **PARAMETERS, in_service=False)
    _run(net, 8)
    controller.apply_aging(net)
    assert controller.soh == 1.0


def test_diverged_power_flow(caplog):
    net = _net([[0.5] * 8], load=[0.0] * 3 + [1e5] * 2 + [0.0] * 3)
    controller = StorageAgingController(net, 0, **PARAMETERS)
    with caplog.at_level(logging.WARNING, logger="storage_aging"):
        _run(net, 8, continue_on_divergence=True)
    assert controller.interval_throughput_mwh == pytest.approx(6 * 0.5 * 0.25)
    assert controller.interval_h == 2.0
    assert sum("did not converge" in record.message for record in caplog.records) == 2


def test_repeated_simulation_continues_and_reset_restores():
    net = _net([[0.5] * 8])
    controller = StorageAgingController(net, 0, **PARAMETERS, initial_soh=0.95)
    _run(net, 8)
    _run(net, 8)
    assert controller.interval_throughput_mwh == pytest.approx(2.0)
    controller.apply_aging(net)
    first = controller.soh
    controller.reset(net)
    assert controller.soh == 0.95
    assert net.storage.at[0, "max_e_mwh"] == pytest.approx(0.95)
    _run(net, 8)
    _run(net, 8)
    controller.apply_aging(net)
    assert controller.soh == first


@pytest.mark.parametrize("duplicate", [copy.deepcopy, lambda net: pp.from_json_string(pp.to_json(net))])
def test_copied_network_continues_identically(duplicate):
    net = _net([[0.5] * 200])
    StorageAgingController(net, 0, **PARAMETERS, update_interval_days=1.0)
    _run(net, 50)
    other = duplicate(net)
    for n in (net, other):
        _run(n, 100)
    assert other.storage.at[0, "max_e_mwh"] < 1.0
    assert other.storage.at[0, "max_e_mwh"] == pytest.approx(net.storage.at[0, "max_e_mwh"], rel=1e-14)


def test_soh_is_never_negative(caplog):
    net = _net([[1.0] * 8])
    controller = StorageAgingController(net, 0, 0.8, cycle_life=0.1, calendar_life_years=1.0)
    _run(net, 8)
    with caplog.at_level(logging.WARNING, logger="storage_aging"):
        controller.apply_aging(net)
    assert controller.soh == 0.0
    assert net.storage.at[0, "max_e_mwh"] == 0.0
    assert "end of life" in caplog.text


class _IteratingController(Controller):
    """Needs several power flows per time step to reach its final storage power."""

    def time_step(self, net, time):
        self.iteration = 0

    def is_converged(self, net):
        return self.iteration >= 3

    def control_step(self, net):
        self.iteration += 1
        net.storage.at[0, "p_mw"] = 0.1 * self.iteration


def test_controller_iterations_are_counted_once():
    net = _net([[0.9] * 8])
    _IteratingController(net)
    controller = StorageAgingController(net, 0, **PARAMETERS)
    p_mw = _run(net, 8)["res_storage.p_mw"][0]
    assert p_mw.to_numpy() == pytest.approx(0.3)
    assert controller.interval_throughput_mwh == pytest.approx(8 * 0.3 * 0.25)


@pytest.mark.parametrize("order, level", [(-1, 0), (5, 0), (0, 3)])
def test_result_is_independent_of_execution_order(order, level):
    net = _net([[0.5] * 8])
    controller = StorageAgingController(net, 0, **PARAMETERS, order=order, level=level)
    _run(net, 8)
    assert controller.interval_throughput_mwh == pytest.approx(1.0)
