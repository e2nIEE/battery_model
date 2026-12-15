import numpy as np
import pytest

import battery_model.simulation as simulation_module
from battery_model.battery_parameters import BatteryParameters
from battery_model.simulation import simulate
from battery_model.solver_parameters import SolverParameters, create_absolute_tolerances
from battery_model.state import BatteryState, create_initial_state


def test_create_initial_state_uses_parameter_defaults():
    params = BatteryParameters()
    state = create_initial_state(initial_soc=0.75, initial_temperature=298.15, params=params)

    assert isinstance(state, BatteryState)
    assert state.rc_voltage_1 == 0.0
    assert state.rc_voltage_2 == 0.0
    assert state.rc_voltage_3 == 0.0
    assert state.soc == 0.75
    assert state.temperature == 298.15
    assert state.solvent_concentration.shape == (params.num_sei_segments,)
    assert np.all(state.solvent_concentration == params.std_solvent_concentration)
    assert state.sei_thickness == params.initial_sei_thickness
    assert state.crack_surface_area == params.initial_crack_surface_area
    assert state.capacity_loss == 0.0


def test_simulate_calls_solver_and_returns_results(monkeypatch):
    params = BatteryParameters(num_sei_segments=3)
    solver = SolverParameters(absolute_tolerances=create_absolute_tolerances(params.num_sei_segments))

    class DummySolution:
        success = True
        t = np.array([0.0, 1.0])
        y = np.array(
            [
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.5, 0.5],
                [293.15, 293.15],
                [1.0e4, 1.0e4],
                [1.0e4, 1.0e4],
                [1.0e4, 1.0e4],
                [1.0e-8, 1.0e-8],
                [0.0, 0.0],
                [0.0, 0.0],
            ],
            dtype=float,
        )
        message = "ok"

    captured = {}

    def fake_solve_ivp(**kwargs):
        captured["kwargs"] = kwargs

        return DummySolution()

    def fake_create_simulation_results(solution, current_profile, params, reset_events):
        captured["create_simulation_results"] = {
            "solution": solution,
            "current_profile": current_profile,
            "params": params,
            "reset_events": reset_events,
        }

        return {"result": "ok"}

    def fake_collect_reset_events(solution, params, current_profile):
        captured["reset_events"] = []

        return []

    monkeypatch.setattr(simulation_module, "solve_ivp", fake_solve_ivp)
    monkeypatch.setattr(simulation_module, "create_simulation_results", fake_create_simulation_results)
    monkeypatch.setattr(simulation_module, "collect_reset_events", fake_collect_reset_events)

    state = BatteryState(
        rc_voltage_1=0.0,
        rc_voltage_2=0.0,
        rc_voltage_3=0.0,
        soc=0.5,
        temperature=293.15,
        solvent_concentration=np.full(params.num_sei_segments, params.std_solvent_concentration, dtype=float),
        sei_thickness=params.initial_sei_thickness,
        crack_surface_area=0.0,
        capacity_loss=0.0,
    )
    current_profile = lambda time: 3.0
    result = simulate(
        time_span=(0.0, 1.0),
        state=state,
        current_profile=current_profile,
        ambient_temperature=298.15,
        params=params,
        solver=solver,
    )

    assert result == {"result": "ok"}
    assert captured["kwargs"]["t_span"] == (0.0, 1.0)
    assert np.array_equal(captured["kwargs"]["y0"], state.to_array())
    assert captured["kwargs"]["method"] == "BDF"
    assert captured["kwargs"]["rtol"] == 1e-6
    assert captured["create_simulation_results"]["current_profile"] is current_profile
    assert captured["create_simulation_results"]["solution"] is not None
    assert captured["create_simulation_results"]["params"] is params
    assert captured["reset_events"] == []
    assert captured["create_simulation_results"]["reset_events"] == []
    assert np.array_equal(captured["kwargs"]["atol"], solver.absolute_tolerances)


def test_simulate_raises_runtime_error_when_solver_fails(monkeypatch):
    params = BatteryParameters()
    solver = SolverParameters(absolute_tolerances=create_absolute_tolerances(params.num_sei_segments))

    assert solver.absolute_tolerances.size == 5 + params.num_sei_segments + 3

    class DummySolution:
        success = False
        t = np.array([0.0, 0.5])
        y = np.array(
            [
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.5, 0.5],
                [293.15, 293.15],
                [1.0e4, 1.0e4],
                [1.0e4, 1.0e4],
                [1.0e4, 1.0e4],
                [1.0e-8, 1.0e-8],
                [0.0, 0.0],
                [0.0, 0.0],
            ],
            dtype=float,
        )
        message = "solver failed"

    def fake_solve_ivp(**kwargs):
        return DummySolution()

    monkeypatch.setattr(simulation_module, "solve_ivp", fake_solve_ivp)

    state = BatteryState(
        rc_voltage_1=0.0,
        rc_voltage_2=0.0,
        rc_voltage_3=0.0,
        soc=0.5,
        temperature=293.15,
        solvent_concentration=np.full(params.num_sei_segments, params.std_solvent_concentration, dtype=float),
        sei_thickness=params.initial_sei_thickness,
        crack_surface_area=0.0,
        capacity_loss=0.0,
    )

    with pytest.raises(RuntimeError, match="Battery simulation failed"):
        simulate(
            time_span=(0.0, 1.0),
            state=state,
            current_profile=lambda time: 0.0,
            ambient_temperature=298.15,
            params=params,
            solver=solver,
            diagnostics=True,
        )
