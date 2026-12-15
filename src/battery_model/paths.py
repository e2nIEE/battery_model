"""
Battery simulation input and output paths.
"""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CURRENT_PROFILE_DIR = PROJECT_ROOT / "current_profiles"
MEASUREMENT_DIR = PROJECT_ROOT / "measurements"
FIGURES_DIR = PROJECT_ROOT / "figures"
RESULTS_DIR = PROJECT_ROOT / "output_data"
RESET_EVENTS_DIR = PROJECT_ROOT / "reset_events"