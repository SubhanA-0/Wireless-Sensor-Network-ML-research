"""Phase 2 smoke test on synthetic data: models fit, statistics behave, CV+ covers.

Run: python tests/smoke_test_phase2.py   (seconds; numbers are not meaningful)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from smoke_test import make_synthetic
from src.config import load_config
from src.data import FEATURES, TARGET
from src.phase2.evaluation import corrected_ttest, cv_plus, holm, interval_scores, level_blocks
from src.phase2.models import MODELS, TrendResidualRegressor, fresh


def main():
    df = make_synthetic(n=150, seed=1)
    X, y = df[FEATURES].to_numpy(float), df[TARGET].to_numpy(float)
    cfg = load_config()
    p2 = {"nested_cv": {"alt_trials": 3, "rs_trials": 3, "bo_trials": 3}}
    cfg["search_space"] = {"n_estimators": [10, 20], "max_depth": [None, 3], "min_samples_split": [2, 4],
                           "min_samples_leaf": [1, 2]}

    # every model fits and predicts finite values
    for name, (fit, _) in MODELS.items():
        p = fit(X[:120], y[:120], cfg, p2, 0).predict(X[120:])
        assert p.shape == (30,) and np.isfinite(p).all(), name
    print("ok: all", len(MODELS), "models fit and predict")

    # the proposed model extrapolates a linear trend better than a plain forest
    Xl = np.column_stack([np.linspace(1, 10, 80)] * 4)
    yl = np.log(Xl[:, 0]) * 2.0
    tr = TrendResidualRegressor(random_state=0).fit(Xl[:60], yl[:60]).predict(Xl[60:])
    rf = MODELS["RF-Default"][0](Xl[:60], yl[:60], cfg, p2, 0).predict(Xl[60:])
    assert np.abs(tr - yl[60:]).mean() < np.abs(rf - yl[60:]).mean()
    print("ok: TR-RF extrapolates a log trend better than RF")

    # statistics
    a = np.r_[1.0, 1.1, 0.9, 1.0, 1.05]
    assert corrected_ttest(a, a, 80, 20)[2] == 1.0
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert sum(len(b) for b in level_blocks([1, 1, 2, 3, 3, 3, 4], min_rows=3)) == 4
    print("ok: t-test, Holm, level blocks")

    # CV+ gives roughly nominal coverage on exchangeable data
    covs = []
    for s in range(5):
        rng = np.random.default_rng(s)
        idx = rng.permutation(len(y))
        tr_i, te_i = idx[:110], idx[110:]
        _, lo, hi = cv_plus(lambda: fresh("LogRidge", 0), X[tr_i], y[tr_i], X[te_i], alpha=0.1, K=10, seed=s)
        covs.append(interval_scores(y[te_i], lo, hi, 0.1)["coverage"])
    assert np.mean(covs) > 0.75, covs
    print(f"ok: CV+ coverage on synthetic data = {np.mean(covs):.2f} (target 0.90)")
    print("\nPhase 2 smoke test passed.")


if __name__ == "__main__":
    main()
