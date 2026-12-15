# Battery and Battery Pack Model

A reduced-order battery aging model for lithium-ion batteries, complemented by a battery pack simulation package with
pandapower integration.

The repository provides two interconnected Python packages:

- **Battery Model:** Simulation of the electrical, thermal, and aging behavior of individual lithium-ion batteries.
- **Battery Pack Model:** Simulation of battery packs based on the battery model, including coupling with pandapower for
power system studies.

The repository contains the implementation and input data required to reproduce the simulations presented in the
associated publication, as well as examples for setting up customized battery simulations and battery pack
simulations.

The scientific model, cell chemistry, parameterization, experimental methods, and evaluation are described in the
associated publication, which is currently being prepared for submission. This README focuses on installing and using the software.

## Repository Structure

```text
battery_model/
├── current_profiles/                   # Current-time profiles for battery cycling-aging simulations
├── docs/                               # Additional software documentation
│   ├── battery_model/
│   │   ├── architecture.md
│   │   ├── input_data.md
│   │   └── simulation_workflow.md
│   └── battery_pack_model/
│       ├── architecture.md
│       ├── input_data.md
│       └── simulation_workflow.md
├── examples/                           # Examples of customized battery simulations
│   ├── calendar_aging.py
│   └── square_wave_cycling_aging.py
├── measurements/                       # Experimental battery capacity measurements
├── power_profiles/                     # Active power profiles for battery pack simulations
├── src/
│   ├── battery_model/                  # Battery model
│   └── battery_pack_model/             # Battery pack model and pandapower
├── tests/                              # Automated tests
│   └── units/
│       ├── battery_model/
│       └── battery_pack_model/
├── .gitignore
├── CITATION.cff
├── LICENSE
├── README.md
├── pyproject.toml
└── pytest.ini
```

For an overview of the package modules, see the [Battery Model Architecture](docs/battery_model/architecture.md) and
[Battery Pack Model Architecture](docs/battery_pack_model/architecture.md).

The simulation workflows are described in the respective
[Battery Model Workflow](docs/battery_model/simulation_workflow.md) and
[Battery Pack Model Workflow](docs/battery_pack_model/simulation_workflow.md) documents.

## Requirements

- Python 3.12 or newer
- pip

The required dependencies, including NumPy, SciPy, Matplotlib, pandas, openpyxl, and pandapower, are specified in
`pyproject.toml` and will be installed automatically.

## Installation

Clone the repository and install the package in editable mode from the repository root:

```bash
git clone https://github.com/e2nIEE/battery_model.git
cd battery_model
python -m pip install -e .
```
For development and running the test suite, install the optional development dependencies:

```bash
python -m pip install -e ".[dev]"
```

## Running Simulations

### Battery Model

#### Reproducing the Publication Results

The predefined calendar- and cycling-aging cases are specified in `src/battery_model/simulation_parameters.py`.

To run the simulations and generate the corresponding output data and plots, execute the simulation runner from the
repository root:

```bash
python -m battery_model.run_battery_simulation
```

The runner executes the predefined simulation cases, records state and current reset events, generates plots, and
exports simulation results as CSV files. Experimental measurements from `measurements/` are included in the plots for the
corresponding conditions.

The measurement files supplied in this repository correspond specifically to the experimental conditions considered
in the associated publication. Their naming convention and file format are described in
[Battery Model Input Data](docs/battery_model/input_data.md).

#### Customized Simulations

Customized simulation cases can be defined using the `AgingCase` class in `src/battery_model/simulation_parameters.py`
and executed with the `run_aging()` function in `src/battery_model/experiments.py`.

The `examples/` directory contains two examples:

- `examples/calendar_aging.py`: Calendar aging at an SOC of 50% and a temperature of 20°C over one year, without applied
current.
- `examples/square_wave_cycling_aging.py`: Cycling aging with an SOC between 0% and 100% and a temperature of 25°C for
10 cycles, with a square-wave current profile.

Run an example from the repository root, for example:

```bash
python examples/calendar_aging.py
```

or

```bash
python examples/square_wave_cycling_aging.py
```

The examples demonstrate how to define a simulation case, run the simulation, and save the results. They do not require
experimental measurement data for execution. Experimental measurements are used for comparison in plots when the
corresponding data are available and explicitly enabled by the plotting call.

For cycling-aging simulations, custom current profiles can be provided as CSV files in `current_profiles/` and
referenced in `CYCLING_CASES_CONFIG` in `src/battery_model/simulation_parameters.py`. The required file format and
configuration options are described in [Battery Model Input Data](docs/battery_model/input_data.md). The simulation
workflow is described in [Battery Model Workflow](docs/battery_model/simulation_workflow.md).

### Battery Pack Model

The Battery Pack Model builds on the Battery Model and represents battery packs composed of individual batteries
connected in series and parallel. It provides interfaces for simulating battery storage units represented by
`pandapower` storage elements.

Two main simulation interfaces are available:

- **Simulation using a pandapower network:** `simulate_storage_from_net()` simulates one time step using the active
power setpoints specified in the network. The updated storage values and battery states are retained for subsequent
calls.
- **Simulation using an Excel power profile:** `simulate_storage_from_excel()` reads active power profiles from an Excel
file, simulates the corresponding time series on a copy of the input network, and exports the simulation results.

The default simulation time step is 15 minutes. The actual battery power is subject to the external active power limits
specified for the storage element and the operating limits of the battery model.

An example demonstrating both simulation interfaces is provided in:
`src/battery_pack_model/run_battery_pack_simulation.py`

The example can be executed from the repository root using:

```bash
python -m battery_pack_model.run_battery_pack_simulation
```

For battery pack simulations, active power profiles can be provided as Excel files in `power_profiles/` and used with
`simulate_storage_from_excel()`. The required file format and battery pack configuration options are described in
[Battery Pack Model Input Data](docs/battery_pack_model/input_data.md). The simulation workflow and available interfaces
are described in [Battery Pack Model Workflow](docs/battery_pack_model/simulation_workflow.md).

## Input Data

The repository contains input data for both simulation packages.

### Battery Model

The repository contains the following input data and model parameters:

- `current_profiles/`: Current-time profiles used for cycling-aging simulations. The profiles are provided as CSV files.
- `measurements/`: Experimental capacity measurements used for comparison with simulation results. The measurements are
provided as CSV files.
- `src/battery_model/simulation_parameters.py`: Electrical, thermal, and aging-related model parameters.

The directory paths to the `measurements/` and `current_profiles/` directories are defined in
`src/battery_model/paths.py`. The data formats, file naming conventions, and requirements for adding input files are
described in [Battery Model Input Data](docs/battery_model/input_data.md).

### Battery Pack Model

The repository contains the following input data and configuration files:

- `power_profiles/`: Active power profiles used for time-series simulations of battery storage units. The profiles are
provided as Excel files.
- `src/battery_pack_model/battery_pack_config.py`: Configuration parameters for individual pandapower storage elements,
including nominal voltage
and ambient temperature.
- `src/battery_pack_model/battery_pack_parameters.py`: Data structure for specifying the number of batteries connected in series and parallel.

The actual series-parallel configuration is determined during battery pack initialization based on the storage
specifications and battery parameters.

The directory paths, configuration options, and input file formats are described in
[Battery Pack Model Input Data](docs/battery_pack_model/input_data.md).

## Output Data

Simulation outputs are generated automatically when the corresponding functions are executed.

### Battery Model

The following directories are created in the repository root as needed:

- `output_data/`: Simulation results in CSV format.
- `figures/`: Plots of selected simulation quantities in PNG and SVG format.
- `reset_events/`: Recorded state and current reset events in CSV format.

### Battery Pack Model

- `output_data_pack/`: Exported battery pack simulation results, including SOC, remaining capacity, requested and actual
active power, and information on applied power limits.

## Tests

The automated unit tests are located in `tests/units/`. They use `pytest` and cover the main components and
functionality of both simulation packages.

The tests for the **Battery Model** cover the electrical, thermal, and aging models, current profiles, simulation setup
and execution, state handling, reset events, and result generation.

The tests for the **Battery Pack Model** cover battery pack configuration and initialization, pack simulation, and
coupling with pandapower.

Install the development dependencies from the repository root:

```bash
python -m pip install -e ".[dev]"
```

Run the complete test suite from the repository root:

```bash
python -m pytest -v
```

To run the tests of a specific module, specify the corresponding test file. For example:

```bash
python -m pytest tests/units/battery_model/test_aging.py
```

The tests are designed to verify individual functions and components independently. They do not replace running the
predefined simulations or comparing simulation results with experimental measurements.

## Documentation

Additional documentation is available in the `docs/` directory:

**Battery Aging Model**

- [Architecture](docs/battery_model/architecture.md): Package structure and responsibilities of the main modules.
- [Simulation Workflow](docs/battery_model/simulation_workflow.md): Setup, execution, and post-processing of
simulations.
- [Input Data](docs/battery_model/input_data.md): Structure and formats of measurement data and current profiles.

**Battery Pack Model**

- [Architecture](docs/battery_pack_model/architecture.md): Package structure and responsibilities of the main modules.
- [Simulation Workflow](docs/battery_pack_model/simulation_workflow.md): Initialization, simulation, and coupling with
pandapower.
- [Input Data](docs/battery_pack_model/input_data.md): Battery pack configuration and power profile formats.

The scientific background and detailed model description are provided in the associated publication.

## Citation

If you use this model or reproduce results with it, please cite the associated publication and the software version
used.

**Software:**

Please use the citation information provided in [`CITATION.cff`](CITATION.cff).

**Associated publication:**

The scientific model and its validation are described in the following manuscript, which is currently being prepared for
submission:

* A basic open-source aging model for lithium-ion battery cells.

## Authors

This software was developed at Fraunhofer Institute for Energy Economics and Energy System Technology (IEE).

For a list of authors, contributors, and project leadership, see [`AUTHORS`](AUTHORS).

## Contact

For questions regarding the software, please contact:

**Tatjana Dabrowski**
Fraunhofer Institute for Energy Economics and Energy System Technology (IEE)
[tatjana.dabrowski@iee.fraunhofer.de](mailto:tatjana.dabrowski@iee.fraunhofer.de)

**Michael Schwalm**
Fraunhofer Institute for Energy Economics and Energy System Technology (IEE)
[michael.schwalm@iee.fraunhofer.de](mailto:michael.schwalm@iee.fraunhofer.de)

## License

This project is distributed under the terms specified in the [`LICENSE`](LICENSE) file.
