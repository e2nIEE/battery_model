"""
Battery pack simulation input and output paths.
"""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

POWER_PROFILE_DIR = PROJECT_ROOT / "power_profiles"
RESULTS_PACK_DIR = PROJECT_ROOT / "output_data_pack"