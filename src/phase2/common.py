"""Small helpers shared by the Phase 2 scripts."""
from pathlib import Path

import yaml

from ..config import ROOT, load_config
from ..data import FEATURES, TARGET, load_data

P2_CONFIG = ROOT / "configs" / "phase2.yaml"


def load_all():
    """(phase-1 cfg, phase-2 cfg, DataFrame, X ndarray, y ndarray)."""
    cfg = load_config()
    with open(P2_CONFIG, "r", encoding="utf-8") as f:
        p2 = yaml.safe_load(f)
    df = load_data(cfg)
    return cfg, p2, df, df[FEATURES].to_numpy(float), df[TARGET].to_numpy(float)


def out(p2, key):
    p = ROOT / p2["paths"][key]
    p.mkdir(parents=True, exist_ok=True)
    return p


def cache_dir(p2):
    p = ROOT / Path(p2["paths"]["tables"]).parent / "cache"
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_raw_with_std(cfg):
    """The raw CSV INCLUDING the std-of-ALE column (only for the leakage ablation)."""
    import pandas as pd

    raw = pd.read_csv(ROOT / cfg["data"]["raw_path"])
    std_col = [c for c in raw.columns if "sd" in c.lower() or "std" in c.lower()]
    if not std_col:
        raise ValueError("The std-of-ALE column is not in data/raw/ale_wsn.csv; re-download the raw UCI file.")
    return raw[FEATURES].to_numpy(float), raw[std_col[0]].to_numpy(float), raw[TARGET].to_numpy(float)
