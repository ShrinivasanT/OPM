"""
Configuration for OPM - Ocean Pollutant Monitoring (CNN detection)
Plastic debris, algal blooms, oil spills.
"""

from pathlib import Path

# Base paths
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"

# --- Plastic Debris (MARIDA) ---
MARIDA_DIR = DATA_DIR / "MARIDA"
MARIDA_PATCHES = MARIDA_DIR / "patches"
MARIDA_SPLITS = MARIDA_DIR / "splits"

# MARIDA: 1=Marine Debris (plastic). We use binary: debris(1) vs background(0)
MARIDA_DEBRIS_CLASS = 1
MARIDA_IMG_SIZE = 256
MARIDA_NUM_BANDS = 10  # RGB + 7 extra Sentinel-2 bands

# --- Oil Spills (Pangaea) - placeholder ---
OIL_SPILLS_DIR = DATA_DIR / "oil_spills"

# --- Algal Blooms (Kaggle) - placeholder ---
ALGAL_BLOOMS_DIR = DATA_DIR / "algal_blooms"

# Training defaults
BATCH_SIZE = 8
EPOCHS = 50
LEARNING_RATE = 1e-4
