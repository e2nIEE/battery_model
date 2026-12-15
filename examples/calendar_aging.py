"""
Example: Calendar aging simulation.

Runs a calendar aging simulation at constant SOC and ambient temperature.
The battery is stored at 50% SOC and 20°C for one year.

The simulation results are plotted and exported as CSV files.
"""

from battery_model.battery_parameters import BatteryParameters
from battery_model.current_profiles import ConstantCurrent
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

    current_profile = ConstantCurrent(0.0)
    calendar_temperature = 293.15
    simulation_time = 365 * 24 * 3600

    case = AgingCase(
        name="SOC = 50%",
        ambient_temperature=calendar_temperature,
        simulation_time=simulation_time,
        current_profile=current_profile,
        soc=0.5,
    )

    # --------------------------------------------------------------
    # Calendar aging test
    # --------------------------------------------------------------

    # Run simulation
    calendar_results = run_aging(
        cases=[case],
        params=params,
        solver=solver,
    )

    # Save reset events
    save_reset_events(
        calendar_results,
        aging_type="calendar",
    )

    # Plot results
    plot_aging_results(
        calendar_results,
        temperatures=[calendar_temperature],
        quantities=PLOT_QUANTITIES,
        aging_type="calendar",
    )

    # Save results to CSV
    save_results_csv(calendar_results, aging_type="calendar")

    return calendar_results


if __name__ == "__main__":
    main()