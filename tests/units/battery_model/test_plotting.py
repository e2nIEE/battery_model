import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from typing import cast

import battery_model.plotting as plotting_module
from battery_model.plotting import (
    _format_parameter,
    _get_quantity,
    _get_quantity_labels,
    _plot_save,
    plot_aging_results,
)
from battery_model.results import SimulationResults


def test_get_quantity_labels_returns_expected_labels():
    title, label = _get_quantity_labels("internal_resistance")

    assert title == "Internal resistance"
    assert label == r"internal resistance $R_{\mathrm{internal}}$ / $\Omega$"


def test_get_quantity_uses_first_solvent_concentration_value_for_special_case():
    class DummySimulation:
        solvent_concentration = np.array([1.0, 2.0, 3.0])

    result = _get_quantity(cast(SimulationResults, cast(object, DummySimulation())), "solvent_concentration_0")

    assert result == 1.0


def test_get_quantity_raises_for_unknown_quantity():
    class DummySimulation:
        pass

    with pytest.raises(
        ValueError,
        match="Unknown quantity 'unknown_quantity'",
    ):
        _get_quantity(cast(SimulationResults, cast(object, DummySimulation())), "unknown_quantity")


def test_format_parameter_handles_temperature_soc_and_case():
    assert _format_parameter("temperature", 298.15) == "T=25.0°C"
    assert _format_parameter("soc", 0.5) == "soc=0.5"
    assert _format_parameter("case", "SOC=50%") == "case=SOC=50%"
    assert _format_parameter("custom", 5) == "custom=5"


def test_plot_save_creates_file_in_output_directory(tmp_path):
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])

    try:
        _plot_save(
            fig,
            "test_plot.png",
            aging_type="calendar",
            output_directory=tmp_path,
        )

        assert (tmp_path / "calendar" / "test_plot.png").exists()
        assert (tmp_path / "calendar" / "test_plot.svg").exists()
    finally:
        plt.close(fig)


def test_plot_aging_results_creates_one_plot_per_temperature_and_quantity(tmp_path, monkeypatch):
    class DummyResult:
        def __init__(self):
            self.result = type(
                "Simulation",
                (),
                {
                    "time": np.array([0.0, 1.0, 2.0]),
                    "remaining_capacity": np.array([4.9, 4.8, 4.7]),
                },
            )()

    results = {
        (293.15, "SOC = 20%"): DummyResult(),
        (293.15, "SOC = 50%"): DummyResult(),
        (303.15, "SOC = 20%"): DummyResult(),
    }

    original_plot_save = plotting_module._plot_save
    def save_to_tmp(fig, filename, aging_type):
        original_plot_save(
            fig,
            filename,
            aging_type,
            output_directory=tmp_path,
        )

    monkeypatch.setattr(plotting_module, "_plot_save", save_to_tmp)

    plot_aging_results(
        results=results,
        temperatures=[293.15, 303.15],
        quantities={"remaining_capacity": "remaining_capacity"},
        aging_type="calendar",
    )

    assert (tmp_path / "calendar" / "calendar_remaining_capacity_T293.png").exists()
    assert (tmp_path / "calendar" / "calendar_remaining_capacity_T303.png").exists()
