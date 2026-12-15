from pathlib import Path

from battery_pack_model.battery_pack_paths import (
    PROJECT_ROOT,
    POWER_PROFILE_DIR,
    RESULTS_PACK_DIR,
)


def test_project_root_is_absolute_path():
    assert isinstance(PROJECT_ROOT, Path)
    assert PROJECT_ROOT.is_absolute()


def test_power_profile_dir():
    assert POWER_PROFILE_DIR == PROJECT_ROOT / "power_profiles"


def test_results_pack_dir():
    assert RESULTS_PACK_DIR == PROJECT_ROOT / "output_data_pack"