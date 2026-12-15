"""
Plotting function for battery simulation results.
"""

import csv
from matplotlib.colors import to_hex
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import re
from typing import Any, cast

from .paths import FIGURES_DIR, MEASUREMENT_DIR
from .results import SimulationResults


_QUANTITY_LABELS = {
    "terminal_voltage": (
        "Terminal voltage",
        r"terminal voltage $U$ / V"
    ),
    "internal_resistance": (
        "Internal resistance",
        r"internal resistance $R_{\mathrm{internal}}$ / $\Omega$"
    ),
    "soc_percent": (
        "State of Charge",
        "SOC / %"
    ),
    "temperature": (
        "Temperature",
        r"temperature $T$ / °C"
    ),
    "remaining_capacity": (
        "Remaining capacity",
        r"remaining capacity $C_r$ / Ah"
    ),
    "capacity_loss_percent": (
        "Capacity loss",
        r"capacity loss $C_{\mathrm{loss}}$ / %"
    ),
    "sei_thickness": (
        "SEI thickness",
        r"SEI thickness $d_{\mathrm{SEI}}$ / m"
    ),
    "crack_surface_area": (
        "Crack surface area",
        r"crack surface area $A_c$ / m$^2$"
    ),
    "solvent_concentration_0": (
        "Solvent concentration surface",
        r"solvent concentration surface $c_{\mathrm{solvent}}$ / mol/m$^3$"
    ),
}


PLOT_QUANTITIES = {
    #"terminal_voltage": "terminal_voltage",
    #"internal_resistance": "internal_resistance",
    #"soc_percent": "soc",
    #"temperature": "temperature",
    "remaining_capacity": "remaining_capacity",
    #"capacity_loss_percent": "capacity_loss",
    #"sei_thickness": "sei_thickness",
    #"crack_surface_area": "crack_surface_area",
    #"solvent_concentration_0": "solvent_concentration_0",
}


CURVE_COLORS = {
    # Calendar aging
    "SOC = 20%": "tab:blue",
    "SOC = 30%": "tab:orange",
    "SOC = 40%": "tab:green",
    "SOC = 50%": "tab:red",
    "SOC = 60%": "tab:purple",
    "SOC = 70%": "tab:brown",
    "SOC = 80%": "tab:pink",
    "SOC = 90%": "tab:gray",

    # Cycling aging
    "SOC: 0 - 25% rated": "tab:blue",
    "SOC: 75 - 100% rated": "tab:orange",
    "SOC: 0 - 100% rated": "tab:green",
    "SOC: 0 - 100% std": "tab:red",
}


def plot_aging_results(
    results,
    temperatures: list[float],
    quantities: dict[str, str],
    aging_type: str,
    measurement_dir: str | Path = MEASUREMENT_DIR,
    plot_measurements: bool = False,
) -> None:
    """
    Plots and saves battery aging simulation results for all battery temperatures and selected quantities in
    PLOT_QUANTITIES. For battery remaining capacity experimental measurement data are plotted as well, if available.
    For each battery temperature and quantity, a separate figure is created.

    Parameters
    ----------
    results:
        Aging simulation results.
    temperatures:
        Battery temperatures for which plots are created.
    quantities:
        Mapping of quantity names to output filename identifiers.
    aging_type:
        Aging type ('calendar' or 'cycling').
    measurement_dir:
        Path to Excel files.
    plot_measurements:
        If 'True', experimental data for capacity loss in 'measurements/' are plotted.
    """

    measurement_dir = Path(measurement_dir)
    seconds_per_month = 30.44 * 24 * 3600
    plot_measurements = plot_measurements and "remaining_capacity" in quantities

    for temperature in temperatures:
        # Load experimental data only if remaining capacity is plotted
        measurements = None

        if plot_measurements:
            measurement_path = measurement_dir / f"{aging_type}_meas_T{temperature:.0f}.csv"

            if not measurement_path.exists():
                raise FileNotFoundError(f"Measurement file not found: {measurement_path}")

            measurements = _load_measurement_curves(measurement_path, aging_type)

        for quantity, filename in quantities.items():
            quantity_title, y_label = _get_quantity_labels(quantity)

            plot_title_full = f"Temperature: {temperature - 273.15:.0f}°C"

            fig, ax = plt.subplots(num=plot_title_full)

            curve_index = 0

            for parameters, result in results.items():
                if parameters[0] != temperature:
                    continue

                curve_key = parameters[1]
                simulation = result.result

                # Plot simulation results
                color = _get_curve_color(curve_key, aging_type, fallback_index=curve_index)
                curve_index += 1

                line, = ax.plot(
                    simulation.time / seconds_per_month,
                    _get_quantity(simulation, quantity),
                    label=f"{curve_key} - sim",
                    color=color,
                )

                # Plot measurements only for remaining capacity
                if quantity == "remaining_capacity" and plot_measurements:
                    measurement_key = _normalize_soc_label(str(curve_key), aging_type)

                    if measurements is not None and measurement_key is not None and measurement_key in measurements:
                        t_meas, y_meas = measurements[measurement_key]

                        ax.plot(
                            t_meas / seconds_per_month,
                            y_meas,
                            linestyle="None",
                            marker="o",
                            markersize=4,
                            color=line.get_color(),
                            label=f"{curve_key} - meas",
                        )

            ax.set_title(plot_title_full)
            ax.set_xlabel("time / months")
            ax.set_ylabel(y_label)
            ax.grid(True)
            ax.legend(loc="lower left", fontsize=8, borderaxespad=0.15)

            fig.tight_layout()
            fig.subplots_adjust(bottom=0.25)

            _plot_save(
                fig,
                f"{aging_type}_{filename}_T{temperature:.0f}.png",
                aging_type,
            )

            plt.close(fig)


def _plot_save(
    fig: plt.Figure,
    filename: str,
    aging_type: str,
    output_directory: str | Path = FIGURES_DIR,
) -> None:
    """
    Saves matplotlib figure to specified output directory.

    Parameters
    ----------
    fig:
        Matplotlib figure.
    filename:
        Output filename.
    aging_type:
        Aging type ("calendar" or "cycling").
    output_directory:
        Root output directory.
    """

    output_directory = Path(output_directory) / aging_type
    output_directory.mkdir(parents=True, exist_ok=True)
    filepath = output_directory / filename

    # PNG
    fig.savefig(
        filepath,
        dpi=300,
        bbox_inches="tight",
    )

    # SVG
    fig.savefig(
        filepath.with_suffix(f".svg"),
        bbox_inches="tight",
    )


def _get_curve_color(
    curve_key: str,
    aging_type: str,
    fallback_index: int = 0,
) -> str:
    """
    Sets curve color from color mapping that unifies colors for specific states of charge and state-of-charge ranges
    and types.

    Parameters
    ----------
    curve_key:
        Curve key.
    aging_type:
        Aging type ("calendar" or "cycling").

    Returns
    -------
    str:
        Curve color.
    """

    if aging_type not in ("calendar", "cycling"):
        raise ValueError(f"Unknown aging type: {aging_type}")

    color_key = curve_key.strip()

    # Use predefined colors where available
    for key, color in CURVE_COLORS.items():
        if aging_type == "calendar" and color_key == key:
            return color

        if aging_type == "cycling" and color_key.startswith(key):
            return color

    # Assign colors to custom cases
    color = cast(tuple[float, float, float, float], plt.get_cmap("tab10")(fallback_index % 10))

    return to_hex(color)


def _get_quantity(
    results: SimulationResults,
    quantity: str,
) -> Any:
    """
    Returns a quantity from SimulationResults.

    Parameters
    ----------
    results:
        Simulation results
    quantity:
        Quantity to extract.

    Returns
    -------
    Any:
        Extracted quantity.

    Raises
    ------
    ValueError:
        If quantity is unknown.
    """

    if quantity == "solvent_concentration_0":
        return results.solvent_concentration[0]

    try:
        return getattr(results, quantity)

    except AttributeError as exc:
        raise ValueError(f"Unknown quantity '{quantity}'") from exc


def _get_quantity_labels(
    quantity: str,
) -> tuple[str, str]:
    """
    Returns title and y-axis label for a quantity.

    Parameters
    ----------
    quantity:
        Quantity to display.

    Returns
    -------
    tuple[str, str]:
        Displayed quantity title and y-axis label from _QUANTITY_LABELS.

    Raises
    ------
    ValueError:
        If labels are undefined.
    """

    try:
        return _QUANTITY_LABELS[quantity]

    except KeyError as exc:
        raise ValueError(f"No labels defined for quantity '{quantity}'") from exc


def _format_parameter(
    name: str,
    value,
) -> str:
    """
    Formats a simulation parameter for plot labels and titles.

    Parameters
    ----------
    name:
       Parameter name.
    value:
        Parameter value.

    Returns
    -------
    str:
        Formated parameter.
    """

    if "temp" in name.lower():
        return f"T={value - 273.15:.1f}°C"

    return f"{name}={value}"


def _normalize_soc_label(
    label: str,
    aging_type: str
) -> tuple | None:
    """
    Normalizes a state-of-charge label to create a consistent key for matching simulation curves with measurement data.

    Parameters
    ----------
    label:
        State-of-charge label from simulation parameters or measurement file.
        Examples: 'SOC = 20%', 'SOC: 0 - 25% rated'.
    aging_type:
        Aging type ('calendar' or 'cycling').

    Returns
    -------
    tuple:
        Normalized key identifying state of charge or state-of-charge range and type.

    Raises
    ------
    ValueError:
        If aging type is unknown.
    """

    numbers = [
        float(value)
        for value in re.findall(r"\d+(?:\.\d+)?", label)
    ]

    if aging_type == "calendar":
        if not numbers:
            return None

        soc = numbers[0]

        if soc <= 1:
            soc *= 100

        return "calendar", round(soc, 6)

    if aging_type == "cycling":
        if len(numbers) < 2:
            return None

        label_lower = label.lower()

        if "std" in label_lower:
            soc_type = "std"
        elif "rated" in label_lower:
            soc_type = "rated"
        else:
            soc_type = label_lower

        return (
            "cycling",
            round(numbers[0], 6),
            round(numbers[1], 6),
            soc_type,
        )

    raise ValueError(f"Unknown aging type: {aging_type}")


def _load_measurement_curves(
    path: Path,
    aging_type: str,
) -> dict[tuple, tuple[np.ndarray, np.ndarray]]:
    """
    Loads measurement curves from a CSV file.
    The first two rows contain battery temperature and state-of-charge information.
    The third row contains column headers.
    Data uses semicolons as separators and commas as decimal separators.

    Parameters
    ----------
    path:
        Path to Excel file.
    aging_type:
        Aging type ('calendar' or 'cycling').

    Returns
    -------
    dict:
        Dictionary mapping normalized state-of-charge keys to tuples containing time and measurement arrays.
    """

    measurements = {}

    with Path(path).open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.reader(file, delimiter=",")

        rows = list(reader)

    soc_headers = rows[1]
    data_rows = rows[3:]

    columns = list(zip(*data_rows))

    for i in range(0, len(columns), 2):
        soc_header = soc_headers[i]

        if not soc_header.strip():
            continue

        soc = soc_header.strip().replace("SOC = ", "")
        soc = soc.replace("%", "")

        key = _normalize_soc_label(soc, aging_type)

        t = np.array([
            float(value) if value.strip() else np.nan
            for value in columns[i]
        ])

        y = np.array([
            float(value) if value.strip() else np.nan
            for value in columns[i + 1]
        ])

        valid = np.isfinite(t) & np.isfinite(y)

        measurements[key] = (t[valid], y[valid])

    return measurements