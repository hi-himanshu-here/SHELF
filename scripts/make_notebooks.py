"""Generate the project notebooks programmatically (clean, reproducible JSON).

Each notebook is thin: it imports the reusable code from src/shelf and focuses
on narrative, exploration and visualisation - not on duplicating pipeline logic.
"""
import nbformat as nbf
from pathlib import Path

NB_DIR = Path("notebooks")
NB_DIR.mkdir(exist_ok=True)

SETUP = (
    "import sys\n"
    "from pathlib import Path\n"
    "sys.path.insert(0, str(Path('..').resolve() / 'src'))\n"
    "import pandas as pd, numpy as np\n"
    "import matplotlib.pyplot as plt\n"
    "from shelf import config, data_io, features, data_split, evaluate\n"
)


def nb(cells):
    n = nbf.v4.new_notebook()
    n["cells"] = cells
    return n


def md(t): return nbf.v4.new_markdown_cell(t)
def code(t): return nbf.v4.new_code_cell(t)


# ---------------------------------------------------------------- 01 EDA
eda = nb([
    md("# 01 — Data Audit & Exploratory Analysis\n\n"
       "Verify the dataset against the proposal and understand what targets are "
       "feasible. Findings are summarised in `docs/data_audit.md`."),
    code(SETUP),
    md("## Load the raw tables"),
    code("orders = data_io.load_customer_orders()\n"
         "picks = data_io.load_picking_waves()\n"
         "products = data_io.load_products()\n"
         "locs = data_io.load_storage_locations()\n"
         "print('orders lines:', len(orders), '| unique orders:', orders.order_number.nunique())\n"
         "print('operators:', orders.operator.nunique(), '| SKUs:', products.reference.nunique())"),
    md("## The decisive finding: every order has ONE timestamp\n"
       "There is no start→completion duration, so lateness cannot be measured. "
       "We predict route-distance effort instead."),
    code("per_order_ts = orders.groupby('order_number')['creation_date'].nunique()\n"
         "print('orders with >1 distinct timestamp:', (per_order_ts > 1).sum())\n"
         "print('distinct timestamps total:', orders.creation_date.nunique())"),
    md("## Order-size distribution"),
    code("lines_per_order = orders.groupby('order_number').size()\n"
         "lines_per_order.clip(upper=20).hist(bins=20)\n"
         "plt.xlabel('order lines (clipped at 20)'); plt.ylabel('orders')\n"
         "plt.title('Most orders are small'); plt.show()"),
    md("## Warehouse layout (storage coordinates)"),
    code("plt.scatter(locs.x, locs.y, s=3, alpha=0.4)\n"
         "plt.xlabel('x (m)'); plt.ylabel('y (m)')\n"
         "plt.title('Storage locations — aisles run along x, stacked in y'); plt.show()"),
])

# ---------------------------------------------------------------- 02 features
feat = nb([
    md("# 02 — Feature Engineering & Target\n\n"
       "Build the per-order feature table and the route-distance target. Logic "
       "lives in `shelf.features`; here we inspect the result."),
    code(SETUP),
    code("table = pd.read_parquet(config.PROCESSED_DIR / 'order_features.parquet')\n"
         "table[features.FEATURE_COLUMNS + [features.TARGET_COLUMN]].describe().T"),
    md("## Target distribution (long right tail)"),
    code("table['route_distance_m'].clip(lower=1).hist(bins=60)\n"
         "plt.xscale('log'); plt.xlabel('route distance (m, log)'); plt.ylabel('orders')\n"
         "plt.title('Route-distance target'); plt.show()"),
    md("## Distance grows with distinct locations (why the baseline works)"),
    code("samp = table.sample(3000, random_state=0)\n"
         "plt.scatter(samp.num_distinct_locs, samp.route_distance_m, s=6, alpha=0.3)\n"
         "plt.xlabel('distinct pick locations'); plt.ylabel('route distance (m)')\n"
         "plt.title('More locations → longer route'); plt.show()"),
])

# ---------------------------------------------------------------- 03 models
models_nb = nb([
    md("# 03 — Model Comparison & Improvement\n\n"
       "From a simple rule to a tuned neural net. Training logic is in "
       "`shelf.models`; see `docs/model_decisions.md` for the full discussion."),
    code(SETUP + "from shelf import pipeline"),
    code("table = pd.read_parquet(config.PROCESSED_DIR / 'order_features.parquet')\n"
         "results, holdout = pipeline.train_and_evaluate(table)\n"
         "comp = evaluate.comparison_frame(results); comp"),
    md("## Visualise the improvement arc"),
    code("from shelf import plots\n"
         "comp_sorted = comp.sort_values('mae', ascending=False)\n"
         "plt.barh(comp_sorted.index, comp_sorted['mae'])\n"
         "plt.xlabel('MAE (m) — lower is better'); plt.title('Model improvement'); plt.show()"),
    md("## Predicted vs actual (best tabular model)"),
    code("yt, yp = holdout['y_test'], holdout['y_pred_gbr']\n"
         "lim = [0, np.percentile(yt, 99)]\n"
         "plt.scatter(yt, yp, s=6, alpha=0.2); plt.plot(lim, lim, 'r--')\n"
         "plt.xlim(lim); plt.ylim(lim)\n"
         "plt.xlabel('actual (m)'); plt.ylabel('predicted (m)')\n"
         "plt.title(holdout['best_model_name'] + ': predicted vs actual'); plt.show()"),
])

# ---------------------------------------------------------------- 04 anomaly
anom = nb([
    md("# 04 — Retrieval Anomaly Detection\n\n"
       "No error labels exist, so this is **anomaly detection**, not verified "
       "error detection. Statistical baseline vs. Isolation Forest."),
    code(SETUP + "from shelf import anomaly"),
    code("picks = data_io.load_picking_waves()\n"
         "stat = anomaly.statistical_tolerance_flags(picks)\n"
         "scores, iso = anomaly.isolation_forest_scores(picks)\n"
         "print('statistical flags:', int(stat.sum()))\n"
         "print('isolation-forest flags:', int(iso.sum()))\n"
         "print('agreement (both):', int((stat & iso).sum()))"),
    md("## Most anomalous picks (for inspection, NOT confirmed errors)"),
    code("picks.assign(score=scores).nlargest(10, 'score')"
         "[['wave_number','reference','size_us','quantity_to_pick','location','operator','score']]"),
])

# ---------------------------------------------------------------- 05 simulation
sim_nb = nb([
    md("# 05 — Route Simulation & Workload\n\n"
       "As-recorded vs. nearest-neighbour routing on the same orders. "
       "Assumptions in `docs/simulation_assumptions.md`."),
    code(SETUP + "from shelf import simulate"),
    code("sim = simulate.run_route_simulation(sample_orders=4000)\n"
         "summary = simulate.summarise_simulation(sim)\n"
         "summary"),
    md("## Estimated distance by policy"),
    code("tot = [sim.distance_recorded_m.sum()/1000, sim.distance_optimised_m.sum()/1000]\n"
         "plt.bar(['as recorded','nearest-neighbour'], tot)\n"
         "plt.ylabel('total walking distance (km)'); plt.title('Routing policy comparison'); plt.show()"),
    md("## Workload across operators (fairness view)"),
    code("by_op = (sim.groupby('operator').distance_optimised_m.sum()/1000).sort_values()\n"
         "plt.barh(by_op.index, by_op.values)\n"
         "plt.xlabel('total optimised distance (km)'); plt.title('Workload by operator'); plt.show()"),
])

for name, n in [("01_data_audit_eda", eda), ("02_feature_engineering", feat),
                ("03_model_comparison", models_nb), ("04_anomaly_detection", anom),
                ("05_route_simulation", sim_nb)]:
    path = NB_DIR / f"{name}.ipynb"
    with open(path, "w", encoding="utf-8") as f:
        nbf.write(n, f)
    print("wrote", path)
