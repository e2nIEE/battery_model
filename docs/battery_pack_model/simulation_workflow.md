# Simulation Workflow

This document describes the simulation workflow of the `battery_pack_model` package and its coupling to pandapower
networks.

The battery pack model uses the electrical, thermal, and aging model implemented in `battery_model`. Each pandapower
storage element is associated with an individual battery pack. The active power setpoints of the storage elements are
used as input for the battery pack simulations.

## Overview

The simulation workflow consists of four main steps:

1. Reading and validating the input data from the pandapower network and the battery pack configurations.
2. Initializing the battery packs, including determining their series-parallel topology.
3. Simulating the battery packs for successive time steps using the requested active power.
4. Updating the corresponding pandapower storage elements with the simulation results.

Two simulation interfaces are provided:

- `simulate_storage_from_net()` simulates one time step using the active power setpoints specified in a pandapower
network.
- `simulate_storage_from_excel()` simulates multiple time steps using active power profiles provided in an Excel file.

## Input data and initialization

### Reading input data

The function `read_battery_pack_inputs()` in `battery_pack_input.py` reads and validates the input data for each
configured storage element.

The input data is obtained from two sources:

- The pandapower network provides the storage properties, including energy limits, initial state of charge, active power
limits, apparent and reactive power values, bus assignment, and service status.
- The dictionary `battery_pack_configs` provides the additional physical parameters of each battery pack, including
nominal voltage and ambient temperature. An optional initial temperature can also be specified.

Storage element indices are used to associate the network data with the corresponding battery pack configurations.

Energy values are converted from MWh to Wh, while power and apparent or reactive power values are converted from MW,
MVA, or Mvar to the corresponding model units.

### Battery pack initialization

The function `initialize_battery_packs()` in `battery_pack_initialization.py` creates one `BatteryPack` instance for
each configured storage element.

The series-parallel topology is calculated automatically based on the storage element's maximum energy, its nominal
voltage, and the nominal voltage and capacity of an individual batteries.

The number of batteries connected in series is determined from the ratio of pack nominal voltage to battery nominal voltage.
The number of parallel strings is determined from the required energy capacity.

Each battery pack is initialized with its initial SOC, ambient temperature, initial temperature, and the corresponding
battery model and solver parameters.

## Battery pack simulation

### Time stepping

The battery pack simulation is performed using discrete time steps. The default time step is 15 minutes (900 seconds)
and can be changed when creating the simulator.

For each time step, `BatteryPack.step()` integrates the battery model over the corresponding time interval using
`scipy.integrate.solve_ivp` and the configured numerical solver.

The requested active power is assumed to be constant over the time step. The internal battery state is retained and used
as the initial state for the next time step.

### Active power setpoints and limits

The requested active power is obtained from the pandapower storage element's `p_mw` value or provided directly as a
power setpoint.

Power values are converted from MW to W before being passed to the battery pack model.

Two types of power limits are considered:

- **External power limits:** The minimum and maximum active power specified by `min_p_mw` and `max_p_mw` in the
pandapower storage element are applied to the requested power.
- **Battery-state-dependent limits:** The battery model applies additional limits depending on the internal battery
state, for example when operating limits of the battery are reached.

If the requested power cannot be achieved, the actual power and the reasons for the limitation are recorded. A warning
is issued.

### Updating the pandapower network

After each simulation step, the following quantities are written back to the corresponding pandapower storage element:

| pandapower column    | Updated quantity                      |
|----------------------|---------------------------------------|
| `p_mw`               | Actual active power in MW             |
| `soc_percent`        | State of charge in %                  |
| `remaining_capacity` | Remaining battery pack capacity in Ah |

The actual active power is calculated from the battery pack voltage and current. Consequently, it can differ from the
requested active power if external or battery-state-dependent limits are active.

The simulation results are also returned as `BatteryPackStepResult` objects, containing the requested and actual power,
pack voltage and current, SOC, remaining capacity, temperature, and power limitation information.

## Simulation workflows

### Simulation using a pandapower network

The function `simulate_storage_from_net()` simulates one time step using the active power setpoints currently specified
in `net.storage.p_mw`.

The workflow is as follows:

1. A pandapower network containing storage elements is provided.
2. A simulator is created for the network if one does not already exist.
3. The active power setpoints are read from the storage elements.
4. The battery packs are simulated for one time step.
5. The actual active power, SOC, and remaining capacity are written back to the corresponding storage elements.
6. The updated network is returned.

The simulator instance is retained for successive calls using the same pandapower network. This ensures that the
internal battery states are preserved between simulation steps. The time step cannot be changed while an existing
simulation is active.

The default time step is 15 minutes.

### Simulation using an Excel power profile

The function `simulate_storage_from_excel()` simulates battery packs using active power profiles provided in an Excel
file.

The Excel file is read using `pandas.read_excel()`. The first column is used as the index, while the remaining columns
contain active power profiles. Each profile column is identified by its pandapower storage element index. The power
values are given in MW and converted to W before the simulation.

The workflow is as follows:

1. A pandapower network and an Excel file containing the power profiles are provided.
2. The Excel file is read and the storage indices and power values are validated.
3. A copy of the input pandapower network is created.
4. The battery packs are initialized for the storage elements included in the power profiles.
5. The profiles are simulated sequentially, retaining the internal battery states between time steps.
6. The updated network is returned, while the original network remains unchanged.
7. The simulation results are exported to an Excel file in `output_data_pack/`.

The output file contains the following quantities for each time step and storage element:

| Column                    | Description                          |
|---------------------------|--------------------------------------|
| `Time step`               | Sequential simulation time step      |
| `Storage index`           | pandapower storage element index     |
| `SOC / %`                 | State of charge                      |
| `Remaining capacity / Ah` | Remaining battery pack capacity      |
| `Requested power / MW`    | Requested active power               |
| `Actual power / MW`       | Actual active power                  |
| `Limit reasons`           | Reasons for active power limitations |

The output filename can be specified using the `output_filename` argument. By default, the results are saved as
`battery_pack_results.xlsx`.

## Power flow calculation

The battery pack coupling can optionally execute a pandapower power flow calculation using `pp.runpp()` after updating
the storage elements.

In the provided `StorageSimulator` implementation, this option is disabled. Therefore, the simulation interfaces
described above update the storage element values but do not automatically execute a pandapower power flow calculation.

## Example

The script `run_battery_pack_simulation.py` demonstrates both simulation workflows:

- Successive simulation steps using active power setpoints specified directly in a pandapower network.
- Simulation using an Excel power profile, with the original network remaining unchanged.

The script serves as an example of how to use the battery pack coupling interfaces.