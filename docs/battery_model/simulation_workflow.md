# Simulation Workflow

This document describes how a simulation is configured, executed, and post-processed in the `battery_model` package.

## 1. Configure the simulation

The standard entry point for reproducing the publication simulations is `run_battery_simulation.py`.

Before running the cases, the script prepares:

- the battery model parameters (`BatteryParameters`).
- the numerical solver settings (`SolverParameters`), including the absolute tolerances created by
`create_absolute_tolerances()`.
- the simulation cases, created by `create_calendar_cases()` or `create_cycling_cases()`.

The predefined cases and their settings are maintained in `simulation_parameters.py`.

## 2. Execute the aging cases

The configured cases are passed to `run_aging()` in `experiments.py`.

For each case, the simulation workflow is:

1. Create the initial battery state using `create_initial_state()`.
2. Set up and execute the case using `simulate()` in `simulation.py`.
3. Integrate the system of differential equations using `solve_ivp()`.
4. Evaluate the battery model through `battery_rhs()` during integration.

The right-hand side combines the aging-related, electrical, and thermal calculations. It also applies the state
constraints and boundary-reset handling. The applied current is obtained from the current profile assigned to the case.

After integration, the solver output is converted into the simulation result structures (`SimulationResults` and
`AgingResults`). Detected reset events are collected for subsequent processing.

## 3. Post-process and save the results

After all cases have been completed, the standard runner performs the following post-processing steps:

- `save_reset_events()` saves the detected reset events,
- `plot_aging_results()` generates plots of the simulation results and experimental measurements,
- `save_results_csv()` exports the simulation results as CSV files.

The output directories are created as needed by the corresponding output functions. Their locations are defined in
`paths.py`.

## 4. Run a custom simulation

A custom simulation follows the same execution and post-processing workflow. The main difference is that the user
defines the `AgingCase` instead of using the predefined case configurations.

The examples in `examples/` illustrate this approach:

- `examples/calendar_aging.py` demonstrates a calendar-aging case without applied
current,
- `examples/square_wave_cycling.py` demonstrates a cycling-aging case with a square-wave current profile.

A custom case can use one of the current-profile implementations in `current_profiles.py`. File-based current profiles
use input files stored in the repository's `current_profiles/` directory.

## Workflow at a glance

```text
Configure battery and solver parameters
                |
                v
       Define aging cases
                |
                v
          run_aging()
                |
                v
       For each aging case
                |
                v
      Create initial state
                |
                v
          simulate()
                |
                v
           solve_ivp()
                |
                v
         battery_rhs()
                |
                v
     Create simulation results
                |
                v
       Collect reset events
                |
                v
       Post-process results
       |        |        |
       v        v        v
   Save reset  Plot    Export
     events   results    CSV
```

The workflow diagram is a high-level overview. The detailed equations and physical interpretation of the model are
provided in the accompanying publication.
