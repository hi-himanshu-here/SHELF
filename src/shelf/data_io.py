"""Load and clean the raw warehouse CSV tables.

All the messy, dataset-specific details live here so the rest of the project
can work with tidy DataFrames:

  * Most files use ';' as a separator; Storage_Location.csv uses ','.
  * String columns are padded with trailing spaces by the WMS export.
  * The order 'creationDate' is 'DD/MM/YYYY HH:MM'.

Each loader validates that the expected columns exist and fails with a clear
message if the dataset is missing or malformed.
"""
from __future__ import annotations

import pandas as pd

from . import config


def _require_columns(df: pd.DataFrame, expected: list[str], source: str) -> None:
    """Raise a helpful error if a loaded table is missing expected columns."""
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(
            f"{source} is missing expected columns {missing}. "
            f"Found columns: {list(df.columns)}"
        )


def _strip_strings(df: pd.DataFrame) -> pd.DataFrame:
    """Remove the trailing-space padding the WMS left in text columns.

    Note: modern pandas (2.x) may read text columns as the new 'str' dtype
    rather than 'object'. We detect both so stripping actually happens - a
    missed strip here silently breaks every location join downstream.
    """
    for col in df.columns:
        # `.str` accessor exists for both object and the new string dtype.
        if pd.api.types.is_string_dtype(df[col]) or df[col].dtype == object:
            df[col] = df[col].str.strip()
    return df


def load_customer_orders() -> pd.DataFrame:
    """Order-line table: one row per (order, item, size). 122,370 rows.

    Returns a cleaned frame with a parsed 'creation_date' column added.
    """
    if not config.CUSTOMER_ORDER_FILE.exists():
        raise FileNotFoundError(
            f"Customer order file not found at {config.CUSTOMER_ORDER_FILE}. "
            "Did you unzip the Mendeley dataset into data/raw/?"
        )
    df = pd.read_csv(config.CUSTOMER_ORDER_FILE, sep=";", dtype=str)
    _require_columns(
        df,
        ["orderNumber", "Reference", "quantity (units)", "creationDate",
         "waveNumber", "operator"],
        "Customer_Order.csv",
    )
    df = _strip_strings(df)

    # Typed columns with clear names (snake_case) for everything downstream.
    df["order_number"] = df["orderNumber"].astype(int)
    df["reference"] = df["Reference"]
    df["size_us"] = pd.to_numeric(df["Size (US)"], errors="coerce")
    df["quantity"] = pd.to_numeric(df["quantity (units)"], errors="coerce")
    df["wave_number"] = pd.to_numeric(df["waveNumber"], errors="coerce").astype("Int64")
    df["operator"] = df["operator"]
    df["customer"] = df["codCustomer"]
    # The timestamp is a wave-release/batch marker (minute precision).
    df["creation_date"] = pd.to_datetime(
        df["creationDate"], format="%d/%m/%Y %H:%M", errors="coerce"
    )
    return df


def load_picking_waves() -> pd.DataFrame:
    """Pick-line table: what was picked, where, by whom. 215,192 rows.

    Each physical unit tends to appear as its own row, so callers that want
    'picks per wave' should aggregate rather than assume one row per item.
    """
    df = pd.read_csv(config.PICKING_WAVE_FILE, sep=";", dtype=str)
    _require_columns(
        df,
        ["waveNumber", "reference", "quantityToPick (units)", "locations", "operator"],
        "Picking_Wave.csv",
    )
    df = _strip_strings(df)
    df["wave_number"] = pd.to_numeric(df["waveNumber"], errors="coerce").astype("Int64")
    df["reference"] = df["reference"]
    df["size_us"] = pd.to_numeric(df["Size (US)"], errors="coerce")
    df["quantity_to_pick"] = pd.to_numeric(df["quantityToPick (units)"], errors="coerce")
    df["location"] = df["locations"]
    df["operator"] = df["operator"]
    return df


def load_products() -> pd.DataFrame:
    """Product catalogue: SKU -> ABC class and sector. 208 rows."""
    df = pd.read_csv(config.PRODUCT_FILE, sep=";", dtype=str)
    _require_columns(df, ["Reference", "ABCCOD", "Sector"], "Product.csv")
    df = _strip_strings(df)
    df = df.rename(columns={"Reference": "reference", "ABCCOD": "abc_class",
                            "Sector": "sector"})
    return df


def load_storage_locations() -> pd.DataFrame:
    """Storage slots with (x, y, z) coordinates in metres. 2,292 rows.

    This table uses ',' as a separator (unlike the others).
    """
    df = pd.read_csv(config.STORAGE_LOCATION_FILE, dtype=str)
    _require_columns(
        df, ["originalLocation", "x", "y", "z"], "Storage_Location.csv"
    )
    df = _strip_strings(df)
    df = df.rename(columns={"originalLocation": "location"})
    for axis in ("x", "y", "z"):
        df[axis] = pd.to_numeric(df[axis], errors="coerce")
    return df[["location", "x", "y", "z"]]


def load_support_points() -> pd.DataFrame:
    """Navigation waypoints (depots, aisle corners). 44 rows.

    'points_specified' is a '(x, y, z)' tuple string; we split it into columns.
    """
    df = pd.read_csv(config.SUPPORT_POINTS_FILE, sep=";", dtype=str)
    _require_columns(df, ["points_specified", "labels"], "Support_Points_Navigation.csv")
    df = _strip_strings(df)
    coords = (
        df["points_specified"].str.strip("()").str.split(",", expand=True).astype(float)
    )
    df["x"], df["y"], df["z"] = coords[0], coords[1], coords[2]
    df = df.rename(columns={"labels": "label"})
    return df[["label", "x", "y", "z"]]
