"""Compares the StorageAgingController with stored results of the original ``AlterungsController``.

This test stays in the private repository, because it needs the original operational controller.
"""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

REFERENCE_DIR = Path(__file__).resolve().parent / "reference"
sys.path.insert(0, str(REFERENCE_DIR))

from scenarios import SCENARIOS, TIME_STEP_H, build_base, simulate
from storage_controller_FB_AbA.voltage_dependent_storage_controller import Storage

from storage_aging import StorageAgingController


class StorageReadingNet(Storage):
    """Original operational controller, but it takes the capacity from net.storage in every time step."""

    def time_step(self, net, time):
        self.max_e_mwh = net.storage.at[self.element_index, "max_e_mwh"]
        super().time_step(net, time)


def _attach(net, index, operation, aging, initial_soh):
    return StorageAgingController(net, index, **aging, initial_soh=initial_soh, time_step_h=TIME_STEP_H)


@pytest.mark.parametrize("name", SCENARIOS)
def test_same_results_as_original(name):
    metadata = json.loads((REFERENCE_DIR / "metadata.json").read_text(encoding="utf-8"))["scenarios"][name]
    limits = {int(bus): values for bus, values in metadata["voltage_limits"].items()}
    expected = pd.read_csv(REFERENCE_DIR / f"{name}.csv", index_col="time_step")

    net, time_steps = build_base(name)
    results, net, controllers = simulate(name, net, time_steps, limits, StorageReadingNet, _attach)

    # The absolute tolerance only covers the rounding of values close to zero and of the power flow solution.
    pd.testing.assert_frame_equal(results, expected, check_exact=False, rtol=1e-9, atol=1e-9, check_index_type=False)

    for index, controller in controllers.items():
        controller.apply_aging(net)
        final = metadata["final"][str(index)]
        for key in ("soh", "equivalent_full_cycles", "cycle_aging", "calendar_aging"):
            assert getattr(controller, key) == pytest.approx(final[key], rel=1e-12), key
        assert net.storage.at[index, "max_e_mwh"] == pytest.approx(final["max_e_mwh"], rel=1e-12)
