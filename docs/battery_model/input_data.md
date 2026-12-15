# Input Data

The battery model uses three types of input data and parameters:

- `measurements/` contains experimental capacity measurements used for comparison with simulation results.
- `current_profiles/` contains current-time profiles used as input for cycling aging simulations.
- `battery_parameters.py` contains the electrical, thermal, and aging-related model parameters.

The paths to the `measurements/` and `current_profiles/` directories are defined in `src/battery_model/paths.py`.

## Experimental measurements

The `measurements/` directory contains measurement files for calendar and cycling aging. The files follow this naming convention:

```text
calendar_meas_T{temperature}.csv
cycling_meas_T{temperature}.csv
```

Here, `{temperature}` is the temperature in kelvin, rounded to an integer for the filename. For example:

```text
calendar_meas_T333.csv
cycling_meas_T308.csv
```

The plotting code selects the measurement file based on the aging type and simulation temperature. Consequently,
the filename convention must be followed for the measurements to be found automatically. Supporting arbitrary
measurement filenames would require adapting the file lookup in `src/battery_model/plotting.py`.

### File structure

Each file contains several measurement series arranged side by side. Each series consists of two columns:

| Column        | Description       | Unit |
|---------------|-------------------|------|
| `t / s`       | Measurement time  | s    |
| `C_meas / Ah` | Measured capacity | Ah   |

The first rows contain metadata identifying the measurement temperature and the individual SOC or cycling aging condition. The number of
measurement series, and therefore the number of columns, can differ between files. Each series is represented by its
own pair of time and capacity columns.

For example, a calendar measurement file may contain several SOC series:

```csv
T = 333.15K,,,,,
SOC = 20%,,SOC = 30%,,SOC = 40%
t / s,C_meas / Ah,t / s,C_meas / Ah,t / s,C_meas / Ah
0,4.9,0,4.9,0,4.9
```

A cycling aging measurement file uses the same paired-column layout. Its condition labels describe the cycling aging
cases, for example `SOC: 0 - 100% std` or `SOC: 0 - 25% rated`.

Keep the metadata rows and the two-column grouping for each measurement series when preparing or modifying these files.
The current plotting implementation expects the repository's measurement-file format. Changing this format may require
corresponding changes to the data-loading code.

## Cycling aging current profiles

The `current_profiles/` directory contains CSV files defining the current as a function of time. Each profile file has two
columns:

| Column      | Description     | Unit |
|-------------|-----------------|------|
| `time_s`    | Time            | s    |
| `current_A` | Applied current | A    |

Example:

```csv
time_s,current_A
0.0,-4.9382173
...
```

The current profile is referenced by filename in `CYCLING_CASES_CONFIG` in `src/battery_model/simulation_parameters.py`.
For example, the configuration can refer to `soc_0_25_rated.csv`; the corresponding file must be present in
`current_profiles/`.

When adding a profile, use the same column names and units, and add or update the corresponding cycling-aging case
configuration so that the simulation uses the new file. The model uses the convention that positive current denotes
charging and negative current denotes discharging.

## Battery model parameters

The battery model parameters are defined in `src/battery_model/battery_parameters.py`.
They include the electrical, thermal, and aging-related parameters required by the battery model.

The parameter values and their physical meaning are described in the accompanying publication.

## Scientific background and provenance

The experimental setup, cell characteristics, and scientific interpretation of the measurement data are described in the
associated publication. Please refer to the paper for those details and cite it when reusing the data or simulation
results.
