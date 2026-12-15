"""
Battery simulation output data.
"""

import csv
import numpy as np
from pathlib import Path

from .paths import RESULTS_DIR
from .results import SimulationResults, AgingResults
from .utils import _sanitize_case_name


def save_results_csv(
    results: dict[tuple[float, str], AgingResults],
    aging_type: str,
    output_directory: str | Path = RESULTS_DIR,
) -> None:
    """
    Saves simulation results specified in _create_results_dict() to a CSV file in specified output directory.

    Parameters
    ----------
    results:
        Simulation results including metadata for cycling aging.
    aging_type:
        Aging type ('calendar' or 'cycling').
    output_directory:
        Root output directory.
    """

    output_directory = Path(output_directory) / aging_type
    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    for (temperature, case), aging_result in results.items():
        case_name = _sanitize_case_name(case)

        filename = (
            f"{aging_type}_"
            f"T{temperature:.0f}_"
            f"{case_name}.csv"
        )

        data = _create_results_dict(aging_result.result)

        keys = list(data.keys())

        with (output_directory / filename).open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:

            writer = csv.writer(
                file,
                delimiter=",",
            )

            writer.writerow(keys)

            for row in zip(*(data[key] for key in keys)):
                writer.writerow(row)


def _create_results_dict(
    simulation: SimulationResults,
) -> dict[str, np.ndarray]:
    """
    Specifies simulation results that are saved.

    Parameters
    ----------
    simulation:
        Simulation results of relevant battery quantities.

    Returns
    -------
    dict[str, np.ndarray]:
        Dictionary of simulation results to be saved.
    """

    data = {
        "time_s": simulation.time,
        "current_A": simulation.current,
        "terminal_voltage_V": simulation.terminal_voltage,
        "internal_resistance_Ohm": simulation.internal_resistance,
        "remaining_capacity_Ah": simulation.remaining_capacity,
        "soc": simulation.soc,
        "temperature_C": simulation.temperature - 273.15,
        "sei_thickness_m": simulation.sei_thickness,
        "crack_surface_area_m2": simulation.crack_surface_area,
        "capacity_loss_Ah": simulation.capacity_loss,
        "sei_bv_current_density_A_m2": simulation.sei_bv_current_density,
        "crack_bv_current_density_A_m2": simulation.crack_bv_current_density,
    }

    # All SEI segments as separate columns
    for i in range(simulation.solvent_concentration.shape[0]):
        data[f"surface_solvent_concentration_{i}_mol_m3"] = (
            simulation.solvent_concentration[i, :]
        )

    return data