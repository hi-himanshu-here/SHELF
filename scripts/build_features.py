"""Build the per-order feature table and save it to data/processed/."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path("src").resolve()))

from shelf import config, features

config.ensure_output_dirs()
print("Building order table (this reads all raw tables and joins them)...")
table = features.build_order_table()

out = config.PROCESSED_DIR / "order_features.parquet"
table.to_parquet(out, index=False)
print(f"Saved {len(table):,} orders -> {out}")

print("\nShape:", table.shape)
print("\nTarget (route_distance_m) summary:")
print(table["route_distance_m"].describe().to_string())
print("\nFeature preview:")
print(table[features.FEATURE_COLUMNS].describe().T.to_string())
print("\nLocation coverage (mean frac of lines with a known location):",
      round(table["loc_coverage"].mean(), 3))
print("\nSample rows:")
print(table.head(5).to_string())
