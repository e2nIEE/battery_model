import numpy as np

from battery_model.battery_parameters import BatteryParameters
from battery_model.current_profiles import ConstantCurrent
from battery_model.reset_events import ResetEvent
from battery_model.results import AgingResults, SimulationResults, create_simulation_results


def test_create_simulation_results_builds_expected_arrays():
    params = BatteryParameters(num_sei_segments=3)
    time = np.array([0.0, 1.0, 2.0])

    solution = type(
        "Solution",
        (),
        {
            "t": time,
            "y": np.array(
                [
                    [0.1, 0.2, 0.3],
                    [0.2, 0.3, 0.4],
                    [0.3, 0.4, 0.5],
                    [0.5, 0.6, 0.7],
                    [293.15, 298.15, 303.15],
                    [1.0e4, 1.1e4, 1.2e4],
                    [1.1e4, 1.2e4, 1.3e4],
                    [1.2e4, 1.3e4, 1.4e4],
                    [1.0e-8, 1.2e-8, 1.4e-8],
                    [0.2, 0.3, 0.4],
                    [0.01, 0.02, 0.03],
                ],
                dtype=float,
            ),
        },
    )()

    result = create_simulation_results(
        solution=solution,
        current_profile=ConstantCurrent(0.5),
        params=params,
        reset_events=[],
    )

    assert np.allclose(result.time, time)
    assert np.allclose(result.current, 0.5)
    assert result.soc.shape == (3,)
    assert np.allclose(result.soc, np.array([0.5, 0.6, 0.7]))
    assert np.allclose(result.soc_percent, np.array([50.0, 60.0, 70.0]))
    assert result.temperature.shape == (3,)
    assert np.allclose(result.temperature, np.array([293.15, 298.15, 303.15]))
    assert result.solvent_concentration.shape == (3, 3)
    assert result.sei_thickness.shape == (3,)
    assert result.crack_surface_area.shape == (3,)
    assert np.allclose(result.capacity_loss, np.array([0.01, 0.02, 0.03]))
    assert np.allclose(result.capacity_loss_percent, np.array([0.20408163, 0.40816327, 0.6122449]))
    assert result.terminal_voltage.shape == (3,)
    assert result.remaining_capacity.shape == (3,)
    assert result.internal_resistance.shape == (3,)
    assert result.sei_bv_current_density.shape == (3,)
    assert result.crack_bv_current_density.shape == (3,)
    assert result.reset_events == []


def test_aging_results_exposes_reset_events_property():
    simulation_result = SimulationResults(
        time=np.array([]),
        current=np.array([]),
        terminal_voltage=np.array([]),
        remaining_capacity=np.array([]),
        internal_resistance=np.array([]),
        soc=np.array([]),
        soc_percent=np.array([]),
        temperature=np.array([]),
        solvent_concentration=np.empty((0, 0)),
        sei_thickness=np.array([]),
        crack_surface_area=np.array([]),
        capacity_loss=np.array([]),
        capacity_loss_percent=np.array([]),
        sei_bv_current_density=np.array([]),
        crack_bv_current_density=np.array([]),
        reset_events=[
            ResetEvent(
                name="event-1",
                state_index=0,
                time=1.0,
                event_value=-0.1,
                reset_value=0.0,
            ),
            ResetEvent(
                name="event-2",
                state_index=1,
                time=2.0,
                event_value=1.1,
                reset_value=1.0,
            ),
        ],
    )

    aged = AgingResults(result=simulation_result, parameters={"soc": 0.5})

    assert len(aged.reset_events) == 2
    assert aged.reset_events[0].name == "event-1"
    assert aged.reset_events[1].name == "event-2"


def test_simulation_results_dataclass_fields_are_present():
    result = SimulationResults(
        time=np.array([0.0]),
        current=np.array([0.5]),
        terminal_voltage=np.array([3.7]),
        remaining_capacity=np.array([4.9]),
        internal_resistance=np.array([0.02]),
        soc=np.array([0.5]),
        soc_percent=np.array([50.0]),
        temperature=np.array([293.15]),
        solvent_concentration=np.array([[1.0e4]]),
        sei_thickness=np.array([1.0e-8]),
        crack_surface_area=np.array([0.2]),
        capacity_loss=np.array([0.01]),
        capacity_loss_percent=np.array([0.2]),
        sei_bv_current_density=np.array([0.0]),
        crack_bv_current_density=np.array([0.0]),
        reset_events=[],
    )

    assert result.time.shape == (1,)
    assert result.current[0] == 0.5
    assert result.soc_percent[0] == 50.0
    assert result.capacity_loss_percent[0] == 0.2
    assert result.reset_events == []
