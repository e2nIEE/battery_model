"""
Simulation interface for battery model.
"""

import numpy as np
from scipy.integrate import solve_ivp
from typing import Callable

from .battery import battery_rhs
from .battery_parameters import BatteryParameters
from .reset_events import collect_reset_events
from .results import create_simulation_results, SimulationResults
from .solver_parameters import SolverParameters
from .state import BatteryState


def simulate(
    time_span: tuple[float, float],
    state: BatteryState,
    current_profile,
    ambient_temperature: float,
    params: BatteryParameters,
    solver: SolverParameters,
    evaluation_times: np.ndarray | None = None,
    diagnostics: bool = False,
) -> SimulationResults:
    """
    Simulates battery model. Throws error if solver fails.

    Parameters
    ----------
    time_span:
        Simulation interval, e.g., time_span = (0.0, 3600.0) -> one hour in 1s steps.
    state:
        Battery state.
    current_profile:
        Battery current profile.
    ambient_temperature:
        Ambient temperature.
    params:
        Battery parameters.
    solver:
        Solver parameters.
    evaluation_times:
        Time steps to evaluate results, e.g., evaluation_times = np.arange(0.0, 3601.0, 60.0) -> results every 60s.
        If 'None', it is chosen automatically.
    diagnostics:
        If 'True', output of state variables and derivatives if solver fails.

    Returns
    -------
    SimulationResults:
        Relevant battery quantities from solver solution.
    """

    def rhs(time: float, state_vector: np.ndarray) -> np.ndarray:
        return battery_rhs(
            time=time,
            state_vector=state_vector,
            current_profile=current_profile,
            ambient_temperature=ambient_temperature,
            params=params,
        )

    solution = solve_ivp(
        fun=rhs,
        t_span=time_span,
        y0=state.to_array(),
        method=solver.method,
        t_eval=evaluation_times,
        rtol=solver.relative_tolerance,
        atol=solver.absolute_tolerances,
        first_step=solver.first_step,
        max_step=solver.maximum_step,
        dense_output=True,
    )

    _check_solver_solution(
        solution=solution,
        rhs=rhs,
        time_span=time_span,
        diagnostics=diagnostics,
    )

    reset_events = collect_reset_events(
        solution=solution,
        params=params,
        current_profile=current_profile,
    )

    results = create_simulation_results(
        solution=solution,
        current_profile=current_profile,
        params=params,
        reset_events=reset_events,
    )

    return results


def _check_solver_solution(
    solution,
    rhs: Callable[[float, np.ndarray], np.ndarray],
    time_span: tuple[float, float],
    diagnostics: bool,
) -> None:
    """
    Throws error if solver fails.

    Parameters
    ----------
    solution:
        Solver solution returned by 'solve_ivp'.
    rhs:
        Right-hand side function used by solver.
    time_span:
        Simulation interval, e.g., time_span = (0.0, 3600.0) -> one hour in 1s steps.
    diagnostics:
        If 'True', output of state variables and derivatives if solver fails.

    Raises
    ------
    RuntimeError:
        If numerical integration fails.
    """

    if solution.success:
        return

    message = (
        "Battery simulation failed.\n"
        f"Solver message: {solution.message}\n"
        f"Last time: {solution.t[-1]:.3f} s "
        f"(requested: {time_span[1]:.3f} s)"
    )

    if diagnostics and solution.t.size > 0:
        y_last = solution.y[:, -1]

        dy_last = rhs(
            solution.t[-1],
            y_last,
        )

        message += (
            "\n\nState at last time step:"
            f"\nSOC: {y_last[3]:.6g}"
            f"\nT: {y_last[4]:.6g}"
            f"\nSEI: {y_last[-3]:.6g}"
            f"\nA_c: {y_last[-2]:.6g}"
            f"\ncapacity: {y_last[-1]:.6g}"
            "\n\nDerivatives:"
            f"\nSOC_dot: {dy_last[3]:.6g}"
            f"\nT_dot: {dy_last[4]:.6g}"
            f"\nSEI_dot: {dy_last[-3]:.6g}"
            f"\nA_c_dot: {dy_last[-2]:.6g}"
            f"\ncapacity_dot: {dy_last[-1]:.6g}"
        )

    raise RuntimeError(message)