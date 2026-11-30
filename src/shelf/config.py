"""Central configuration: paths, constants, and the random seed.

Keeping every tunable setting here means experiments are reproducible and we
never scatter machine-specific absolute paths through the codebase.
"""
from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Project paths (all relative to the project root, so this works on any machine)
# ---------------------------------------------------------------------------
# config.py lives in  <root>/src/shelf/config.py  -> go up 3 levels for <root>.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw" / "Order Picking Dataset from a Warehouse of a Footwear Manufacturing Company"
PROCESSED_DIR = DATA_DIR / "processed"

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
METRICS_DIR = RESULTS_DIR / "metrics"
MODELS_DIR = RESULTS_DIR / "models"

DOCS_DIR = PROJECT_ROOT / "docs"

# ---------------------------------------------------------------------------
# Raw file names (exactly as they appear in the Mendeley dataset)
# ---------------------------------------------------------------------------
CUSTOMER_ORDER_FILE = RAW_DIR / "Customer_Order.csv"
PICKING_WAVE_FILE = RAW_DIR / "Picking_Wave.csv"
PRODUCT_FILE = RAW_DIR / "Product.csv"
STORAGE_LOCATION_FILE = RAW_DIR / "Storage_Location.csv"
SUPPORT_POINTS_FILE = RAW_DIR / "Support_Points_Navigation.csv"

# ---------------------------------------------------------------------------
# Reproducibility and evaluation
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
SEEDS = (0, 1, 2, 3, 4)       # repeated runs for stochastic models
TEST_FRACTION = 0.2           # most recent 20% of waves -> test set
VALIDATION_FRACTION = 0.2     # fraction of all rows -> validation (tuning)

# ---------------------------------------------------------------------------
# Modelling assumptions (the data has no clock times; these are ASSUMPTIONS)
# ---------------------------------------------------------------------------
WALK_SPEED_MPS = 1.2          # picker walking speed
HANDLING_S_PER_UNIT = 10.0    # time to find and pick one unit
MIN_LOCATED_SHARE = 0.95      # waves with fewer located picks have unreliable distances
DELAY_QUANTILE = 0.75         # "long task" = estimated time above this training quantile
BATCH_MAX_STOPS = 25          # no recorded wave visits more than 25 distinct locations


def ensure_output_dirs() -> None:
    """Create the results/ output folders if they do not yet exist."""
    for folder in (PROCESSED_DIR, RESULTS_DIR, FIGURES_DIR, METRICS_DIR, MODELS_DIR):
        folder.mkdir(parents=True, exist_ok=True)

BATCH_CAPACITY_UNITS = 24      # observed cart size: 78.7% of waves hold exactly 24 units
