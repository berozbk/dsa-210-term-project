"""Small helpers shared by all scripts. Run scripts from the repo root:  python src/01_prepare.py"""
import json, pathlib, yaml
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
CFG = yaml.safe_load(open(ROOT / "config.yaml"))
PROC, FIG, RES = ROOT / "data/processed", ROOT / "figures", ROOT / "results"
for p in (PROC, FIG, RES): p.mkdir(parents=True, exist_ok=True)
SEED = CFG["random_seed"]

def savefig(name):
    plt.tight_layout(); plt.savefig(FIG / f"{name}.png", dpi=130); plt.close()

def save_result(name, obj):
    json.dump(obj, open(RES / f"{name}.json", "w"), indent=2,
              default=lambda o: o.item() if hasattr(o, "item") else str(o))

def load_daily():
    """Daily table. The first and last day of the export are partial days, so we drop them."""
    d = pd.read_csv(PROC / "daily.csv", parse_dates=["date"])
    return d.iloc[1:-1].reset_index(drop=True)

def load_events(): return pd.read_csv(PROC / "events.csv", parse_dates=["ts"])
