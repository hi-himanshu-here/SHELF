"""
Quick exploratory audit of the SHELF warehouse dataset.
Run with the project venv. Prints findings to stdout so we can
reconcile the proposal counts and decide which ML targets are feasible.
"""
from pathlib import Path
import pandas as pd

# The raw dataset lives in a subfolder with a long human-readable name.
RAW_DIR = Path("data/raw/Order Picking Dataset from a Warehouse of a Footwear Manufacturing Company")


def load_semicolon(name):
    """Most tables in this dataset use ';' as the separator (not comma)."""
    return pd.read_csv(RAW_DIR / name, sep=";", dtype=str)


def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# ---------------------------------------------------------------------------
# Customer_Order.csv  -- the order/retrieval-line table (the heart of Task A)
# ---------------------------------------------------------------------------
section("Customer_Order.csv")
orders = load_semicolon("Customer_Order.csv")
# Strip whitespace padding that the WMS export left in string columns.
orders = orders.apply(lambda c: c.str.strip() if c.dtype == "object" else c)
print("shape:", orders.shape)
print("columns:", list(orders.columns))
print("\nunique orderNumber:", orders["orderNumber"].nunique())
print("unique operators:", orders["operator"].nunique())
print("operator values:", sorted(orders["operator"].unique()))
print("unique customers:", orders["codCustomer"].nunique())
print("unique waveNumber:", orders["waveNumber"].nunique())
print("unique Reference (SKU):", orders["Reference"].nunique())

# How many distinct timestamps, and what is their granularity?
ts = pd.to_datetime(orders["creationDate"], format="%d/%m/%Y %H:%M", errors="coerce")
print("\ncreationDate parsed OK:", ts.notna().sum(), "/", len(ts))
print("creationDate min:", ts.min(), " max:", ts.max())
print("distinct creationDate values:", orders["creationDate"].nunique())

# KEY QUESTION: does one order have ONE timestamp or MANY (start..end)?
per_order_ts = orders.groupby("orderNumber")["creationDate"].nunique()
print("\norders with >1 distinct timestamp:", (per_order_ts > 1).sum())
print("max distinct timestamps in a single order:", per_order_ts.max())

# Lines per order (order size in rows)
lines_per_order = orders.groupby("orderNumber").size()
print("\nlines per order: min/median/mean/max =",
      lines_per_order.min(), lines_per_order.median(),
      round(lines_per_order.mean(), 2), lines_per_order.max())

print("\nsample rows:")
print(orders.head(8).to_string())

# ---------------------------------------------------------------------------
# Picking_Wave.csv  -- what actually got picked, with locations
# ---------------------------------------------------------------------------
section("Picking_Wave.csv")
wave = load_semicolon("Picking_Wave.csv")
wave = wave.apply(lambda c: c.str.strip() if c.dtype == "object" else c)
print("shape:", wave.shape)
print("columns:", list(wave.columns))
print("unique waveNumber:", wave["waveNumber"].nunique())
print("unique operator:", wave["operator"].nunique())
print("unique locations:", wave["locations"].nunique())
print("\nsample rows:")
print(wave.head(8).to_string())

# ---------------------------------------------------------------------------
# Storage_Location.csv -- coordinates (comma-separated, different format!)
# ---------------------------------------------------------------------------
section("Storage_Location.csv")
loc = pd.read_csv(RAW_DIR / "Storage_Location.csv", dtype=str)
print("shape:", loc.shape)
print("columns:", list(loc.columns))
print("\nsample rows:")
print(loc.head(5).to_string())

# ---------------------------------------------------------------------------
# Product.csv
# ---------------------------------------------------------------------------
section("Product.csv")
prod = load_semicolon("Product.csv")
prod = prod.apply(lambda c: c.str.strip() if c.dtype == "object" else c)
print("shape:", prod.shape)
print("columns:", list(prod.columns))
print("ABCCOD counts:\n", prod["ABCCOD"].value_counts())
print("sample:\n", prod.head().to_string())

# ---------------------------------------------------------------------------
# Does every order location in the wave exist in Storage_Location?
# ---------------------------------------------------------------------------
section("JOIN CHECK: wave locations vs Storage_Location")
wave_locs = set(wave["locations"].unique())
known_locs = set(loc["originalLocation"].str.strip().unique())
missing = wave_locs - known_locs
print("distinct wave locations:", len(wave_locs))
print("known storage locations:", len(known_locs))
print("wave locations NOT found in Storage_Location:", len(missing))
print("examples missing:", list(sorted(missing))[:10])
