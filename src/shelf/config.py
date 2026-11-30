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
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Train/test split
# ---------------------------------------------------------------------------
# We split CHRONOLOGICALLY (by order creation date) rather than randomly, because
# the real use case is "estimate effort for *future* orders". A random split would
# let the model peek at orders from the same day as the test set.
TEST_FRACTION = 0.2          # most recent 20% of time -> test set
VALIDATION_FRACTION = 0.2    # of the remaining training data, held out for tuning


def ensure_output_dirs() -> None:
    """Create the results/ output folders if they do not yet exist."""
    for folder in (PROCESSED_DIR, RESULTS_DIR, FIGURES_DIR, METRICS_DIR, MODELS_DIR):
        folder.mkdir(parents=True, exist_ok=True)
