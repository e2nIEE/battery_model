from pathlib import Path

from battery_model.paths import (
    PROJECT_ROOT,
    CURRENT_PROFILE_DIR,
    MEASUREMENT_DIR,
    FIGURES_DIR,
    RESULTS_DIR,
    RESET_EVENTS_DIR,
)


def test_project_root_is_resolved_path():
    assert isinstance(PROJECT_ROOT, Path)
    assert PROJECT_ROOT.is_absolute()
    assert PROJECT_ROOT == Path(PROJECT_ROOT).resolve()


def test_data_directories_are_relative_to_project_root():
    assert CURRENT_PROFILE_DIR == PROJECT_ROOT / "current_profiles"
    assert MEASUREMENT_DIR == PROJECT_ROOT / "measurements"
    assert FIGURES_DIR == PROJECT_ROOT / "figures"
    assert RESULTS_DIR == PROJECT_ROOT / "output_data"
    assert RESET_EVENTS_DIR == PROJECT_ROOT / "reset_events"