"""
Example: Square-wave cycling simulation.

Runs a cycling aging simulation with a square-wave current profile.
The battery is repeatedly charged from 0% to 100% SOC and discharged
back to 0% SOC for ten cycles.

The simulation results are plotted and exported as CSV files.
"""

from battery_model.battery_parameters import BatteryParameters
from battery_model.current_profiles import SquareWaveCurrent
from battery_model.experiments import run_aging
from battery_model.plotting import plot_aging_results, PLOT_QUANTITIES
from battery_model.reset_events import save_reset_events
from battery_model.save_and_export import save_results_csv
from battery_model.simulation_parameters import AgingCase
from battery_model.solver_parameters import SolverParameters, create_absolute_tolerances


def main():
    # --------------------------------------------------------------
    # Battery parameters
    # --------------------------------------------------------------

    params = BatteryParameters()

    # --------------------------------------------------------------
    # Solver parameters
    # --------------------------------------------------------------

    solver = SolverParameters(absolute_tolerances=create_absolute_tolerances(params.num_sei_segments))

    # --------------------------------------------------------------
    # Aging case
    # --------------------------------------------------------------

    current_profile = SquareWaveCurrent(
        amplitude=4.9,
        offset=0.0,
        period=4 * 3600.0,
        duty_cycle=50.0,
    )
    cycling_temperatures = 298.15
    number_of_cycles = 10

    case = AgingCase(
        name="square wave cycling",
        ambient_temperature=cycling_temperatures,
        simulation_time=number_of_cycles * current_profile.period,
        current_profile=current_profile,
        soc=0.0,
    )

    # --------------------------------------------------------------
    # Cycling aging test
    # --------------------------------------------------------------

    # Run simulation
    cycling_results = run_aging(
        cases=[case],
        params=params,
        solver=solver,
    )

    # Save reset events
    save_reset_events(
        cycling_results,
        aging_type="cycling",
    )

    # Plot results
    plot_aging_results(
        cycling_results,
        temperatures=[cycling_temperatures],
        quantities=PLOT_QUANTITIES,
        aging_type="cycling",
    )

    # Save results to csv
    save_results_csv(cycling_results, aging_type="cycling")

    return cycling_results


if __name__ == "__main__":
    main()
