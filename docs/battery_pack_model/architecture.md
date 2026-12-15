# Battery Pack Model Architecture

This document gives an overview of the Python package `battery_pack_model` and the responsibilities of its main modules.
The underlying battery model is provided by the separate package `battery_model`. Its architecture and implementation
are described in [Battery Model Architecture](../battery_model/architecture.md).

## Package structure

The package is located in `src/battery_pack_model/`.

| Module                           | Responsibility                                                                                                                     |
|----------------------------------|------------------------------------------------------------------------------------------------------------------------------------|
| `battery_pack.py`                | Provides the battery pack model and its simulation step.                                                                           |
| `battery_pack_config.py`         | Provides the battery pack configuration parameters.                                                                                |
| `battery_pack_coupling.py`       | Provides the interface for coupling battery packs to pandapower storage elements and simulating power setpoints or power profiles. |
| `battery_pack_initialization.py` | Provides the functions for initializing battery packs from the input data and model parameters.                                    |
| `battery_pack_input.py`          | Reads and processes the input data required for battery pack simulations from pandapower networks.                                 |
| `battery_pack_parameters.py`     | Provides the battery pack parameters, including the number of batteries connected in series and parallel.                          |
| `battery_pack_paths.py`          | Provides paths to power profile input files and generated simulation results.                                                      |
| `run_battery_pack_simulation.py` | Provides an example script demonstrating the two simulation workflows coupled to pandapower.                                       |

## Main simulation components

The implementation can be understood in three groups:

- **Configuration and initialization:** `battery_pack_config.py` defines the physical pack configurations,
`battery_pack_input.py` reads and prepares the simulation inputs, and `battery_pack_initialization.py` determines the
series-parallel configuration and initializes the battery packs using `battery_pack_parameters.py`.
- **Battery pack model:** `battery_pack.py` implements the pack-level behavior and uses the individual battery model
provided by `battery_model`.
- **Simulation and grid coupling:** `battery_pack_coupling.py` provides the interfaces for simulating battery packs
using pandapower networks or Excel-based power profiles. `battery_pack_paths.py` defines the relevant input and output
paths, while `run_battery_pack_simulation.py` demonstrates the available workflows.

## Relationship to the battery model

The battery pack model builds on the battery model implemented in `battery_model`.

The battery model describes the electrical, thermal, and aging behavior of an individual battery. The pack model
combines multiple batteries connected in series and parallel and simulates their behavior at pack level.

The dependency between the packages is one-directional:

- `battery_pack_model` uses functionality provided by `battery_model`.
- `battery_model` is independent of `battery_pack_model`.

## Main user-facing interfaces

The package provides two interfaces for simulations coupled to pandapower:

- `simulate_storage_from_net()` simulates one time step using the active power setpoints specified in a pandapower
network. The same network is updated after each step, and the battery states are retained between successive steps.
- `simulate_storage_from_excel()` simulates active power profiles provided in an Excel file. The simulation is
performed on a copy of the input network, leaving the original network unchanged. The simulation results are exported to
an Excel file.

The script `run_battery_pack_simulation.py` demonstrates both workflows.