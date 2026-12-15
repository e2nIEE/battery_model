import csv

from battery_model.battery_parameters import BatteryParameters
from battery_model.reset_events import ResetEvent, save_reset_events


def test_save_reset_events_writes_csv(tmp_path):
    params = BatteryParameters()

    class DummyResult:
        def __init__(self):
            self.parameters = {
                "name": "SOC=50%-charge, test",
                "soc": 0.5,
            }
            self.reset_events = [
                ResetEvent(
                    name="soc",
                    state_index=3,
                    time=2.5,
                    event_value=1.2,
                    reset_value=1.0,
                )
            ]

    results = {(params.reference_temperature, 0.5): DummyResult()}
    save_reset_events(results, "calendar", output_directory=tmp_path)
    csv_path = tmp_path / "calendar" / f"calendar_reset_T{params.reference_temperature:.0f}.csv"

    assert csv_path.exists()

    with csv_path.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.reader(file))

    assert rows[0] == [
        "case",
        "time_s",
        "variable",
        "event_value",
        "reset_value",
    ]
    assert rows[1] == [
        "SOC50_charge_test",
        "2.5",
        "soc",
        "1.2",
        "1.0",
    ]