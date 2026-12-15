import numpy as np
from types import SimpleNamespace

import battery_model.experiments as experiments_module
from battery_model.battery_parameters import BatteryParameters
from battery_model.current_profiles import ConstantCurrent
from battery_model.simulation_parameters import AgingCase
from battery_model.solver_parameters import SolverParameters


class SynchronousExecutor:
    def __init__(self, max_workers):
        self.max_workers = max_workers

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def map(self, function, *iterables):
        return map(function, *iterables)


def test_run_aging_uses_case_name_and_ambient_temperature_as_key(monkeypatch):
    params = BatteryParameters()
    solver = SolverParameters(absolute_tolerances=np.ones(9, dtype=float) * 1e-6)
    cases = [
        AgingCase(
            soc=0.2,
            current_profile=ConstantCurrent(0.0),
            name="SOC20",
            ambient_temperature=293.15,
            simulation_time=3600.0,
        ),
        AgingCase(
            soc=0.8,
            current_profile=ConstantCurrent(0.5),
            name="SOC80",
            ambient_temperature=303.15,
            simulation_time=7200.0,
        ),
    ]

    def fake_create_initial_state(initial_soc, initial_temperature, params):
        return {"soc": initial_soc, "temperature": initial_temperature}

    def fake_simulate(time_span, state, current_profile, ambient_temperature, params, solver):
        time = np.array(time_span)

        return SimpleNamespace(
            time=time,
            current=np.full(len(time), current_profile(0.0)),
            temperature=np.full(len(time), state["temperature"]),
        )

    monkeypatch.setattr(experiments_module, "create_initial_state", fake_create_initial_state)
    monkeypatch.setattr(experiments_module, "simulate", fake_simulate)
    monkeypatch.setattr(experiments_module,"ProcessPoolExecutor", SynchronousExecutor)

    results = experiments_module.run_aging(
        cases=cases,
        params=params,
        solver=solver,
        max_workers=1,
    )

    assert set(results.keys()) == {(293.15, "SOC20"), (303.15, "SOC80")}
    assert results[(293.15, "SOC20")].parameters == {"soc": 0.2, "name": "SOC20"}
    assert results[(303.15, "SOC80")].parameters == {"soc": 0.8, "name": "SOC80"}
    assert np.array_equal(results[(293.15, "SOC20")].result.time, np.array([0.0, 3600.0]))
    assert np.array_equal(results[(303.15, "SOC80")].result.time, np.array([0.0, 7200.0]))
    assert np.all(results[(293.15, "SOC20")].result.current == 0.0)
    assert np.all(results[(303.15, "SOC80")].result.current == 0.5)
    assert np.all(results[(293.15, "SOC20")].result.temperature == 293.15)
    assert np.all(results[(303.15, "SOC80")].result.temperature == 303.15)


def test_run_aging_uses_temperature_override_for_initial_state(monkeypatch):
    params = BatteryParameters()
    solver = SolverParameters(absolute_tolerances=np.ones(9, dtype=float) * 1e-6)

    case = AgingCase(
        soc=0.5,
        current_profile=ConstantCurrent(0.0),
        name="SOC50",
        ambient_temperature=293.15,
        simulation_time=3600.0,
    )

    def fake_create_initial_state(initial_soc, initial_temperature, params):
        return {"soc": initial_soc, "temperature": initial_temperature}

    received_ambient_temperatures = []

    def fake_simulate(time_span, state, current_profile, ambient_temperature, params, solver):
        received_ambient_temperatures.append(ambient_temperature)

        return SimpleNamespace(temperature=np.full(2, state["temperature"]))

    monkeypatch.setattr(experiments_module,"create_initial_state", fake_create_initial_state)
    monkeypatch.setattr(experiments_module, "simulate", fake_simulate)
    monkeypatch.setattr(experiments_module,"ProcessPoolExecutor", SynchronousExecutor)

    results = experiments_module.run_aging(
        cases=[case],
        params=params,
        solver=solver,
        temperature=298.15,
        max_workers=1,
    )

    result = results[(293.15, "SOC50")].result

    assert np.all(result.temperature == 298.15)
    assert received_ambient_temperatures == [293.15]
