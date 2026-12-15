# Battery Model Architecture

This document gives an overview of the Python package `battery_model` and the responsibilities of its main modules.
The package implements the electrical, thermal, and aging behavior of an individual battery. The scientific background,
equations, cell chemistry, parameterization, and experimental validation are described in the accompanying publication.

## Package structure

The package is located in `src/battery_model/`.

| Module                      | Responsibility                                                                                                                                                                                               |
|-----------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `aging.py`                  | Provides the aging-related functions and state derivatives, including SEI growth, solvent diffusion, crack formation, and capacity loss.                                                                     |
| `battery.py`                | Provides the battery right-hand side for the numerical solver and calculates the battery current and electrical state.                                                                                       |
| `battery_parameters.py`     | Provides the electrical, thermal, and aging-related battery model parameters.                                                                                                                                |
| `circuit.py`                | Provides the equivalent-circuit functions, including remaining capacity, RC resistances, open-circuit voltage, and terminal voltage as well as state derivatives, including RC voltages and state-of-charge. |
| `current_profiles.py`       | Provides the current-profile interface and its implementations, including constant, file-based, and square-wave profiles.                                                                                    |
| `experiments.py`            | Provides `run_aging()`, which runs a collection of aging cases and returns their results.                                                                                                                    |
| `paths.py`                  | Provides paths to input data and generated output directories.                                                                                                                                               |
| `plotting.py`               | Provides plotting functions for visualizing simulation results and experimental measurements.                                                                                                                |
| `reset_events.py`           | Detects, collects, and saves state- and current-reset events during a simulation.                                                                                                                            |
| `results.py`                | Provides the simulation result data structures and creates simulation results from solver output.                                                                                                            |
| `run_battery_simulation.py` | Provides the main entry point for running the predefined calendar and cycling aging simulations.                                                                                                             |
| `save_and_export.py`        | Exports simulation results to CSV files.                                                                                                                                                                     |
| `simulation.py`             | Sets up and executes an individual simulation using the numerical solver.                                                                                                                                    |
| `simulation_parameters.py`  | Provides `AgingCase` and the predefined calendar and cycling aging cases.                                                                                                                                    |
| `solver_parameters.py`      | Provides solver settings and creates the absolute-tolerance values used by the solver.                                                                                                                       |
| `state.py`                  | Provides the battery state representation and creates the initial state for a simulation.                                                                                                                    |
| `thermal.py`                | Provides the thermal functions, including dissipated power and internal resistance as well as the temperature derivative.                                                                                    |
| `utils.py`                  | Provides shared utilities for temperature-dependent factors, state constraints, and boundary handling.                                                                                                       |

## Main simulation components

The implementation can be understood in four groups:

- **Model parameters and state:** `battery_parameters.py`, `simulation_parameters.py`, `solver_parameters.py`, and
`state.py` define the battery parameters, simulation cases, solver settings, and battery state.
- **Battery model:** `aging.py`, `battery.py`, `circuit.py`, `thermal.py`, and `utils.py` implement the electrical,
thermal, and aging-related model equations and supporting calculations.
- **Simulation and execution:** `current_profiles.py` defines the current inputs, `simulation.py` executes an individual
simulation, `experiments.py` provides the interface for running a collection of cases, and `run_battery_simulation.py`
executes the predefined simulations.
- **Results and output:** `plotting.py`, `reset_events.py`, `results.py`, `save_and_export.py`, and `paths.py` handle
simulation results, reset-event records, visualization, and data export.

## Main user-facing interfaces

For predefined publication calendar and cycling aging cases, the main entry point is:

```powershell
python -m battery_model.run_battery_simulation
```

For custom simulations, define an `AgingCase` in `simulation_parameters.py` and pass it to `run_aging()` from
`experiments.py`. The scripts in `examples/` demonstrate this workflow.

The module descriptions reflect the current package structure. Internal helper functions are intentionally not listed
individually, their detailed implementation is part of the source code.
