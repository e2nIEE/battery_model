"""
Battery simulation results.
"""

from dataclasses import dataclass
import numpy as np

from .aging import calculate_sei_overpotential, calculate_bv_current_density
from .battery import calculate_battery_electrical_state, calculate_battery_current_from_profile
from .battery_parameters import BatteryParameters
from .circuit import calculate_remaining_capacity
from .reset_events import ResetEvent
from .state import BatteryState
from .utils import get_state_constraints, reset_state_to_boundary


@dataclass(slots=True)
class SimulationResults:
    """
    Definition of time series of relevant battery quantities.

    Parameters
    ----------
    time:
        Simulation time.
    terminal_voltage:
        Battery voltage.
    remaining_capacity:
        Battery remaining capacity.
    internal_resistance:
        Battery internal resistance.
    soc:
        State of charge.
    soc_percent:
        State of charge in percent.
    temperature:
        Battery temperature.
    solvent_concentration:
        Solvent concentration in the SEI.
    sei_thickness:
        SEI thickness.
    crack_surface_area:
        Crack surface area.
    capacity_loss:
        Battery capacity loss.
    capacity_loss_percent:
        Battery capacity loss in percent.
    sei_bv_current_density:
        Butler-Volmer current density for SEI growth.
    crack_bv_current_density:
        Butler-Volmer current density for crack growth.
    reset_events:
        List of reset events.
    """

    time: np.ndarray
    current: np.ndarray
    terminal_voltage: np.ndarray
    remaining_capacity: np.ndarray
    internal_resistance: np.ndarray
    soc: np.ndarray
    soc_percent: np.ndarray
    temperature: np.ndarray
    solvent_concentration: np.ndarray
    sei_thickness: np.ndarray
    crack_surface_area: np.ndarray
    capacity_loss: np.ndarray
    capacity_loss_percent: np.ndarray
    sei_bv_current_density: np.ndarray
    crack_bv_current_density: np.ndarray
    reset_events: list[ResetEvent]


@dataclass(frozen=True)
class AgingResults:
    """
    Definition of simulation results including metadata for cycling aging.

    Parameters
    ----------
    result:
        Simulation results.
    parameters:
        Parameters of aging case ('soc' and 'case.name').
    """

    result: SimulationResults
    parameters: dict[str, float | str]

    @property
    def reset_events(self):
        return self.result.reset_events


def create_simulation_results(
    solution,
    current_profile,
    params: BatteryParameters,
    reset_events: list[ResetEvent],
) -> SimulationResults:
    """
    Creates relevant battery quantities from solver solution.

    Parameters
    ----------
    solution:
        Solution returned by scipy.integrate.solve_ivp.
    current_profile:
        Battery current profile.
    params:
        Battery parameters.
    reset_events:
        List for reset events.

    Returns
    -------
    SimulationResults:
        Simulation results.
    """

    n = solution.t.size

    current = np.empty(n)
    terminal_voltage = np.empty(n)
    remaining_capacity = np.empty(n)
    internal_resistance = np.empty(n)
    sei_bv_current_density = np.empty(n)
    crack_bv_current_density = np.empty(n)

    reset_states = np.empty_like(solution.y)
    state_constraints = get_state_constraints(params)

    for i in range(n):
        reset_states[:, i] = reset_state_to_boundary(
            state_vector=solution.y[:, i],
            state_constraints=state_constraints,
            num_sei_segments=params.num_sei_segments,
        )

        state = BatteryState.from_array(
            state_vector=reset_states[:, i],
            num_sei_segments=params.num_sei_segments,
        )

        current[i] = calculate_battery_current_from_profile(
            time=solution.t[i],
            current_profile=current_profile,
            state=state,
            params=params,
        )

        terminal_voltage[i], internal_resistance[i] = (
            calculate_battery_electrical_state(
                current=float(current[i]),
                state=state,
                params=params,
            )
        )

        remaining_capacity[i] = calculate_remaining_capacity(state, params)

        sei_overpotential = calculate_sei_overpotential(
            state=state,
            oversizing=params.oversizing,
            halfcell_potential=state.rc_voltage_1,
        )

        sei_bv_current_density[i], crack_bv_current_density[i] = calculate_bv_current_density(
            state=state,
            overpotential=sei_overpotential,
            params=params,
        )

    capacity_loss = reset_states[-1]

    return SimulationResults(
        time=solution.t,
        current=current,
        terminal_voltage=terminal_voltage,
        internal_resistance=internal_resistance,
        remaining_capacity=remaining_capacity,
        soc=reset_states[3],
        soc_percent=100.0 * reset_states[3],
        temperature=reset_states[4],
        solvent_concentration=reset_states[5:5 + params.num_sei_segments],
        sei_thickness=reset_states[-3],
        crack_surface_area=reset_states[-2],
        capacity_loss=capacity_loss,
        capacity_loss_percent=100.0 * capacity_loss / params.nominal_capacity,
        sei_bv_current_density=sei_bv_current_density,
        crack_bv_current_density=crack_bv_current_density,
        reset_events=reset_events,
    )