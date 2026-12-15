"""
Test script for battery model simulations.

Unless otherwise specified, the code uses the units s, m, A, K, mol and derived units V, Ω, J, F, W.
Battery capacity and open-circuit voltage inputs are in Ah and mV, respectively.
These values are converted within the calculations.
"""

from .battery_parameters import BatteryParameters
from .experiments import run_aging
from .plotting import plot_aging_results, PLOT_QUANTITIES
from .reset_events import save_reset_events
from .save_and_export import save_results_csv
from .simulation_parameters import (
    CALENDAR_CASES_CONFIG,
    CYCLING_CASES_CONFIG,
    create_calendar_cases,
    create_cycling_cases,
)
from .solver_parameters import SolverParameters, create_absolute_tolerances


"""
Run battery simulations.
"""

def main() -> None:
    # --------------------------------------------------------------
    # Battery parameters
    # --------------------------------------------------------------

    params = BatteryParameters()

    # --------------------------------------------------------------
    # Solver parameters
    # --------------------------------------------------------------

    solver = SolverParameters(
        absolute_tolerances=create_absolute_tolerances(params.num_sei_segments),
    )

    # --------------------------------------------------------------
    # Calendar aging test
    # --------------------------------------------------------------

    # Run simulation
    calendar_results = run_aging(
        cases=create_calendar_cases(),
        params=params,
        solver = solver
    )

    # Save reset events
    save_reset_events(calendar_results, aging_type="calendar")

    # Plot results
    calendar_temperatures = list(CALENDAR_CASES_CONFIG.keys())
    plot_aging_results(
        calendar_results,
        temperatures=calendar_temperatures,
        quantities=PLOT_QUANTITIES,
        aging_type="calendar",
        plot_measurements=True,
    )

    # Save results to csv
    save_results_csv(calendar_results, aging_type="calendar")

    # --------------------------------------------------------------
    # Cycling aging test
    # --------------------------------------------------------------

    # Run simulation
    cycling_results = run_aging(
        cases=create_cycling_cases(),
        params=params,
        solver=solver
    )

    # Save reset events
    save_reset_events(
        cycling_results,
        aging_type="cycling",
    )

    # Plot results
    cycling_temperatures = list(CYCLING_CASES_CONFIG.keys())
    plot_aging_results(
        cycling_results,
        temperatures=cycling_temperatures,
        quantities=PLOT_QUANTITIES,
        aging_type="cycling",
        plot_measurements=True,
    )

    # Save results to csv
    save_results_csv(cycling_results, aging_type="cycling")


if __name__ == "__main__":
    main()