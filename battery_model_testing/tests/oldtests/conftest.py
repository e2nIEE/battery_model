# battery_model_testing/ in den Suchpfad, damit "storage_controller_FB_AbA" importierbar ist
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
