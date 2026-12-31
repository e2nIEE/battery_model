"""Scenarios for comparing the original and the refactored storage aging controller.

Both implementations run on exactly the same networks, profiles and operational controllers. Only the
function that attaches the aging controllers differs.
"""

import copy
import importlib.util
import sys
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pandapower as pp
import pandas as pd
from pandapower.control import ConstControl
from pandapower.timeseries import DFData, OutputWriter, run_timeseries

REFERENCE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = REFERENCE_DIR.parents[2]
ORIGINAL_ROOT = PROJECT_ROOT / "battery_model_testing"

if str(ORIGINAL_ROOT) not in sys.path:
    sys.path.insert(0, str(ORIGINAL_ROOT))

TIME_STEP_H = 0.25
RECYCLE = {"trafo": False, "gen": False, "bus_pq": True}

# Aging is accelerated in the synthetic case, so that the feedback on the operation becomes visible.
SCENARIOS: dict[str, dict[str, Any]] = {
    "synthetic": {
        "num_steps": 960,
        "aging": {"soh_eol": 0.8, "cycle_life": 60.0, "calendar_life_years": 1.0, "update_interval_days": 2.0},
        "storages": [
            {"bus": 2, "p_mw": 1.0, "e_mwh": 2.0, "initial_soc_percent": 50.0, "initial_soh": 1.0},
            {"bus": 3, "p_mw": 0.5, "e_mwh": 1.0, "initial_soc_percent": 30.0, "initial_soh": 0.9},
        ],
    },
    "simbench": {
        "start": "2016-05-29",
        "num_days": 3,
        "aging": {"soh_eol": 0.8, "cycle_life": 6000.0, "calendar_life_years": 15.0, "update_interval_days": 1.0},
        "storages": [
            {"bus": 15, "p_mw": 1.0, "e_mwh": 2.0, "initial_soc_percent": 50.0, "initial_soh": 1.0},
            {"bus": 68, "p_mw": 0.5, "e_mwh": 1.0, "initial_soc_percent": 50.0, "initial_soh": 1.0},
            {"bus": 96, "p_mw": 0.3, "e_mwh": 0.6, "initial_soc_percent": 50.0, "initial_soh": 1.0},
        ],
    },
}

# Attaches an aging controller: (net, storage_index, operational_controller, aging_parameters, initial_soh)
AttachAging = Callable[[Any, int, Any, dict[str, float], float], Any]


def _synthetic_net(num_steps: int) -> tuple[Any, range]:
    """Radial 20 kV feeder with smooth daily load and PV profiles."""
    net = pp.create_empty_network()
    buses = [pp.create_bus(net, 20.0) for _ in range(4)]
    pp.create_ext_grid(net, buses[0])
    for from_bus, to_bus in pairwise(buses):
        pp.create_line(net, from_bus, to_bus, 6.0, "NA2XS2Y 1x95 RM/25 12/20 kV")
    hours = np.arange(num_steps) * TIME_STEP_H
    load = 1.2 + 0.6 * np.sin(2 * np.pi * (hours - 13.0) / 24.0) + 0.1 * np.sin(2 * np.pi * hours / 7.0)
    pv = 4.0 * np.clip(np.sin(2 * np.pi * (hours - 6.0) / 24.0), 0.0, None) * (1.0 + 0.2 * np.sin(hours / 30.0))
    for element, create, profile in (("load", pp.create_load, load), ("sgen", pp.create_sgen, pv)):
        indices = [create(net, bus, 0.0) for bus in buses[2:]]
        data = pd.DataFrame({indices[0]: 0.6 * profile, indices[1]: 0.4 * profile})
        ConstControl(net, element, "p_mw", indices, profile_name=indices, data_source=DFData(data), recycle=RECYCLE)
    return net, range(num_steps)


def _simbench_net(start: str, num_days: int, storages: list[dict[str, float]]) -> tuple[Any, range]:
    """SimBench network used in the original example script, including its profiles."""
    path = ORIGINAL_ROOT / "tests" / "speicher_spannungsregelung_linear.py"
    spec = importlib.util.spec_from_file_location("original_linear_example", path)
    assert spec is not None and spec.loader is not None
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    net, profiles = example.lade_netz(example.SB_CODE, storages)
    time_steps, _ = example.bestimme_zeitraum(net, start, num_days)
    example.verbinde_profile(net, profiles)
    return net, time_steps


def build_base(name: str) -> tuple[Any, range]:
    """Return the network without storages and the time steps of a scenario."""
    scenario = SCENARIOS[name]
    if name == "synthetic":
        return _synthetic_net(scenario["num_steps"])
    return _simbench_net(scenario["start"], scenario["num_days"], scenario["storages"])


def voltage_limits(net: Any, time_steps: range, name: str) -> dict[int, list[float]]:
    """Voltage limits per storage bus: 5, 20, 80 and 95 % quantiles of the voltage without storages."""
    net = copy.deepcopy(net)
    writer = OutputWriter(net, time_steps, output_path=None, log_variables=[("res_bus", "vm_pu")])
    run_timeseries(net, time_steps, verbose=False)
    voltages = writer.output["res_bus.vm_pu"]
    return {
        s["bus"]: [float(voltages[s["bus"]].quantile(q)) for q in (0.05, 0.2, 0.8, 0.95)]
        for s in SCENARIOS[name]["storages"]
    }


def simulate(
    name: str,
    net: Any,
    time_steps: range,
    limits: dict[int, list[float]],
    operation_class: type,
    attach_aging: AttachAging,
) -> tuple[pd.DataFrame, Any, dict[int, Any]]:
    """Run a scenario and return the time series, the network and the aging controllers."""
    from storage_controller_FB_AbA.storage_controller_boundaries import StorageControllerBoundaries

    scenario = SCENARIOS[name]
    net = copy.deepcopy(net)
    aging_controllers = {}
    for s in scenario["storages"]:
        index = int(pp.create_storage(net, s["bus"], 0.0, max_e_mwh=s["e_mwh"], sn_mva=s["p_mw"]))
        low_critical, low, high, high_critical = limits[s["bus"]]
        operation = operation_class(
            net,
            index,
            recycle=RECYCLE,
            boundaries=StorageControllerBoundaries(
                critical_undervoltage_pu=low_critical,
                undervoltage_pu=low,
                overvoltage_pu=high,
                critical_overvoltage_pu=high_critical,
            ),
        )
        operation.soc_percent = net.storage.at[index, "soc_percent"] = s["initial_soc_percent"]
        aging_controllers[index] = attach_aging(net, index, operation, scenario["aging"], s["initial_soh"])
    writer = OutputWriter(
        net,
        time_steps,
        output_path=None,
        log_variables=[
            ("res_bus", "vm_pu"),
            ("res_line", "loading_percent"),
            ("res_storage", "p_mw"),
            ("storage", "soc_percent"),
            ("storage", "max_e_mwh"),
        ],
    )
    run_timeseries(net, time_steps, verbose=False)
    out = writer.output
    columns: dict[str, Any] = {"line_loading_max_percent": out["res_line.loading_percent"].max(axis=1)}
    for index in aging_controllers:
        columns[f"p_mw_{index}"] = out["res_storage.p_mw"][index]
        columns[f"soc_percent_{index}"] = out["storage.soc_percent"][index]
        columns[f"max_e_mwh_{index}"] = out["storage.max_e_mwh"][index]
        columns[f"vm_pu_{index}"] = out["res_bus.vm_pu"][net.storage.at[index, "bus"]]
    return pd.DataFrame(columns).astype(float).rename_axis("time_step"), net, aging_controllers
