# Input Data

The battery pack model uses three types of input data and parameters:

- `battery_pack_config.py` contains the physical configuration parameters for individual battery packs, such as nominal
- voltage and ambient temperature.
- `battery_pack_parameters.py` contains the data structure for specifying the number of batteries connected in series
and parallel.
- `power_profiles/` contains active power profiles used as input for battery pack simulations.

The path to the `power_profiles/` directory is defined in `src/battery_pack_model/battery_pack_paths.py`.

## Battery pack configurations

The physical configuration parameters for individual battery packs are defined in
`src/battery_pack_model/battery_pack_config.py` in the dictionary `battery_pack_configs`.

Each entry is assigned to a pandapower storage element index and specifies the physical parameters of the corresponding
battery pack.

The following parameters are currently defined:

| Parameter             | Description                                              | Unit |
|-----------------------|----------------------------------------------------------|------|
| `nominal_voltage`     | Nominal DC voltage of the battery pack                   | V    |
| `ambient_temperature` | Ambient temperature used for the battery pack simulation | K    |

Example:

```python
battery_pack_configs = {
    0: {
        "nominal_voltage": 1300.0,
        "ambient_temperature": 298.15,
    },
}
```

The dictionary key corresponds to the index of the pandapower storage element.

## Battery pack parameters

The `BatteryPackParameters` dataclass in `src/battery_pack_model/battery_pack_parameters.py` defines the data structure
used to represent the series-parallel configuration of a battery pack.

It contains the following parameters:

| Parameter                | Description                                                 |
|--------------------------|-------------------------------------------------------------|
| `num_batteries_series`   | Number of batteries connected in series per parallel string |
| `num_batteries_parallel` | Number of parallel strings in the battery pack              |

Both parameters must be integers greater than or equal to one.

The class also provides the property `num_batteries`, which returns the total number of batteries, calculated as the
product of `num_batteries_series` and `num_batteries_parallel`.

The concrete values for each battery pack are determined during initialization in
`src/battery_pack_model/battery_pack_initialization.py`.

## Power profiles

The `power_profiles/` directory contains Excel files defining active power profiles for battery pack simulations.

The example simulation script uses the following file: `power_profiles/p_mw.xlsx`

The Excel file contains a header row and power values in MW. The first column is read as the DataFrame index and
contains time labels. The remaining columns contain the active power profiles for individual pandapower storage
elements. The column headers identify the corresponding storage element indices.

The profile values are read using `pandas` and converted from MW to W before being passed to the battery pack model.

The time labels in the first column are not used to determine the simulation time steps. Instead, the simulation time
step is specified separately when calling the simulation function. It defaults to 15 minutes (900 seconds).

When adding a power profile, use one column for each pandapower storage element to be simulated. The column headers must
correspond to valid storage element indices, and the profile values must be numeric and given in MW.

## Battery model

The battery pack model uses the battery model implemented in the `battery_model` package. The electrical, thermal, and
aging-related battery parameters, as well as the associated input data, are described in
[Battery Model – Input Data](../battery_model/input_data.md).

The scientific background, cell characteristics, and parameter provenance are described in the accompanying publication.