"""Create the reference results with the original, unmodified ``AlterungsController``.

Run only on purpose, because it overwrites the reference: ``python generate_reference.py``
"""

import hashlib
import json
import platform
from importlib.metadata import version

from scenarios import ORIGINAL_ROOT, REFERENCE_DIR, SCENARIOS, TIME_STEP_H, build_base, simulate, voltage_limits
from storage_controller_FB_AbA.alterungs_controller import (
    AlterungsController,
    AlterungsParameter,
    alterung_abschliessen,
)
from storage_controller_FB_AbA.voltage_dependent_storage_controller import Storage

ORIGINAL_FILES = [
    "alterungs_controller.py",
    "voltage_dependent_storage_controller.py",
    "storage_controller_boundaries.py",
]


def attach_original(net, index, operation, aging, initial_soh):
    """Attach the original aging controller."""
    parameters = AlterungsParameter(aging["soh_eol"], aging["cycle_life"], aging["calendar_life_years"])
    return AlterungsController(
        net, index, operation, parameters, aging["update_interval_days"], initial_soh, TIME_STEP_H
    )


def main() -> None:
    """Simulate all scenarios and write the time series and the metadata."""
    folder = ORIGINAL_ROOT / "storage_controller_FB_AbA"
    metadata: dict = {
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("pandapower", "simbench", "pandas", "numpy", "scipy", "numba")},
        "original_sha256": {
            f: hashlib.sha256((folder / f).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for f in ORIGINAL_FILES
        },
        "scenarios": {},
    }
    for name in SCENARIOS:
        net, time_steps = build_base(name)
        limits = voltage_limits(net, time_steps, name)
        results, net, controllers = simulate(name, net, time_steps, limits, Storage, attach_original)
        throughput = {i: float(results[f"p_mw_{i}"].abs().sum() * TIME_STEP_H) for i in controllers}
        alterung_abschliessen(net)
        metadata["scenarios"][name] = {
            "voltage_limits": limits,
            "final": {
                i: {
                    "soh": c.soh,
                    "equivalent_full_cycles": c.efc,
                    "cycle_aging": c.soh_verlust_zyk,
                    "calendar_aging": c.soh_verlust_kal,
                    "max_e_mwh": float(net.storage.at[i, "max_e_mwh"]),
                    "energy_throughput_mwh": throughput[i],
                }
                for i, c in controllers.items()
            },
        }
        results.to_csv(REFERENCE_DIR / f"{name}.csv", float_format="%.17g", lineterminator="\n")
        print(name, results.shape, json.dumps(metadata["scenarios"][name]["final"], indent=1))
    (REFERENCE_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
