import csv
import numpy as np

from battery_model.results import AgingResults, SimulationResults
from battery_model.save_and_export import _create_results_dict, save_results_csv


def create_dummy_simulation_results():
    return SimulationResults(
        time=np.array([0.0, 1.0]),
        current=np.array([0.5, 0.5]),
        terminal_voltage=np.array([3.7, 3.6]),
        internal_resistance=np.array([0.02, 0.021]),
        remaining_capacity=np.array([4.9, 4.8]),
        soc=np.array([0.5, 0.6]),
        soc_percent=np.array([50.0, 60.0]),
        temperature=np.array([293.15, 298.15]),
        solvent_concentration=np.array([
            [1.0e4, 2.0e4],
            [3.0e4, 4.0e4],
        ]),
        sei_thickness=np.array([1.0e-8, 1.2e-8]),
        crack_surface_area=np.array([0.2, 0.3]),
        capacity_loss=np.array([0.01, 0.02]),
        capacity_loss_percent=np.array([0.2, 0.4]),
        sei_bv_current_density=np.array([1.0e-6, 2.0e-6]),
        crack_bv_current_density=np.array([3.0e-6, 4.0e-6]),
        reset_events=[],
    )


def test_create_results_dict_has_expected_keys_and_values():
    data = _create_results_dict(create_dummy_simulation_results())

    assert list(data.keys()) == [
        "time_s",
        "current_A",
        "terminal_voltage_V",
        "internal_resistance_Ohm",
        "remaining_capacity_Ah",
        "soc",
        "temperature_C",
        "sei_thickness_m",
        "crack_surface_area_m2",
        "capacity_loss_Ah",
        "sei_bv_current_density_A_m2",
        "crack_bv_current_density_A_m2",
        "surface_solvent_concentration_0_mol_m3",
        "surface_solvent_concentration_1_mol_m3",
    ]
    assert np.allclose(data["time_s"], [0.0, 1.0])
    assert np.allclose(data["current_A"], [0.5, 0.5])
    assert np.allclose(data["temperature_C"], [20.0, 25.0])
    assert np.allclose(data["surface_solvent_concentration_0_mol_m3"], [1.0e4, 2.0e4])
    assert np.allclose(data["surface_solvent_concentration_1_mol_m3"], [3.0e4, 4.0e4])
    assert np.allclose(data["terminal_voltage_V"], [3.7, 3.6])
    assert np.allclose(data["internal_resistance_Ohm"], [0.02, 0.021])
    assert np.allclose(data["remaining_capacity_Ah"], [4.9, 4.8])
    assert np.allclose(data["soc"], [0.5, 0.6])
    assert np.allclose(data["sei_thickness_m"], [1.0e-8, 1.2e-8])
    assert np.allclose(data["crack_surface_area_m2"], [0.2, 0.3])
    assert np.allclose(data["capacity_loss_Ah"], [0.01, 0.02])
    assert np.allclose(data["sei_bv_current_density_A_m2"], [1.0e-6, 2.0e-6])
    assert np.allclose(data["crack_bv_current_density_A_m2"], [3.0e-6, 4.0e-6])


def test_save_results_csv_writes_expected_csv_structure(tmp_path):
    simulation = create_dummy_simulation_results()
    results = {
        (293.15, "SOC=50%"): AgingResults(result=simulation, parameters={"soc": 0.5}),
        (303.15, "SOC=50%-charge"): AgingResults(result=simulation, parameters={"soc": 0.5}),
    }
    save_results_csv(results, "calendar", output_directory=tmp_path)
    csv1 = tmp_path / "calendar" / "calendar_T293_SOC50.csv"
    csv2 = tmp_path / "calendar" / "calendar_T303_SOC50_charge.csv"

    assert csv1.exists()
    assert csv2.exists()

    with csv1.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.reader(file, delimiter=","))

    assert rows[0][0] == "time_s"
    assert rows[0][1] == "current_A"
    assert rows[1][0] == "0.0"
    assert rows[1][1] == "0.5"
    assert rows[1][2] == "3.7"
