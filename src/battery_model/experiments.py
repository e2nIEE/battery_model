"""
Battery aging experiments.
"""

from concurrent.futures import ProcessPoolExecutor

from .battery_parameters import BatteryParameters
from .results import AgingResults
from .simulation import simulate
from .simulation_parameters import AgingCase
from .solver_parameters import SolverParameters
from .state import create_initial_state


def run_aging(
    cases: list[AgingCase],
    params: BatteryParameters,
    solver: SolverParameters,
    temperature: float | None = None,
    max_workers=4,
) -> dict[tuple[float, str], AgingResults]:
    """
    Runs calendar or cycling aging simulations in parallel.

    Parameters
    ----------
    cases:
        Aging cases.
    params:
        Battery parameters.
    solver:
        Solver parameters.
    temperature:
        Battery temperature.
    max_workers:
        Maximum number of workers.

    Returns
    -------
    dict:
        Simulation results indexed by (ambient_temperature, case.name).
    """

    with ProcessPoolExecutor(max_workers) as executor:
        case_results = executor.map(
            _run_aging_case,
            cases,
            [params] * len(cases),
            [solver] * len(cases),
            [temperature] * len(cases),
        )

        results = dict(case_results)

    return results


def _run_aging_case(
    case: AgingCase,
    params: BatteryParameters,
    solver: SolverParameters,
    temperature: float | None,
) -> tuple[tuple[float, str], AgingResults]:
    """
    Runs single calendar or cycling aging case.

    Parameters
    ----------
    case:
        Aging case.
    params:
        Battery parameters.
    solver:
        Solver parameters.
    temperature:
        Battery temperature.

    Returns
    -------
    dict:
        Simulation results for a single case indexed by (ambient_temperature, case.name).
    """

    ambient_temperature = case.ambient_temperature

    initial_temperature = (
        ambient_temperature
        if temperature is None
        else temperature
    )

    state = create_initial_state(
        initial_soc=case.soc,
        initial_temperature=initial_temperature,
        params=params,
    )

    result = simulate(
        time_span=(0.0, case.simulation_time),
        state=state,
        current_profile=case.current_profile,
        ambient_temperature=ambient_temperature,
        params=params,
        solver=solver,
    )

    return (
        (ambient_temperature, case.name),
        AgingResults(
            result=result,
            parameters={"soc": case.soc, "name": case.name},
        ),
    )