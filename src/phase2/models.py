"""Model zoo for Phase 2.

Every model is a function `fit_<name>(X_train, y_train, cfg, p2, seed) -> fitted estimator`.
Any hyperparameter tuning happens INSIDE that function, using the training data only, so the same
function can be dropped into an outer cross-validation loop (nested CV) without leakage.

Models
  RF-Default  : Random Forest with scikit-learn defaults (Phase 1 baseline)
  RF-GS/RS/BO : the base paper's method -- RF tuned by Grid / Random / Bayesian search (code reused from Phase 1)
  ET          : Extra-Trees (500 trees, defaults)
  GBR         : gradient boosting, tuned by random search
  SVR         : RBF support vector regression, tuned by random search (the model used by the dataset authors)
  kNN         : k-nearest neighbours, tuned
  GPR         : Gaussian process, ARD-RBF + white noise, hyperparameters by marginal likelihood
  LogRidge    : ridge on log-features + pairwise interactions (the "trend" part of the proposed model alone)
  TR-RF       : PROPOSED. log-linear trend (LogRidge) + Random Forest fitted to the trend residuals
"""
import numpy as np
from scipy.stats import loguniform, randint, uniform
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, RandomizedSearchCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline, make_pipeline as sk_make_pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, PolynomialFeatures, StandardScaler
from sklearn.svm import SVR

from ..tuning import OPTIMIZERS, make_pipeline as rf_pipeline

ALPHAS = np.logspace(-4, 3, 30)


# ---------------------------------------------------------------- building blocks

def log_ridge(interactions=True):
    """log(x) -> [pairwise products] -> standardise -> RidgeCV.  A smooth, monotone-friendly trend model."""
    steps = [FunctionTransformer(np.log)]
    if interactions:
        steps.append(PolynomialFeatures(degree=2, interaction_only=True, include_bias=False))
    steps += [StandardScaler(), RidgeCV(alphas=ALPHAS)]
    return sk_make_pipeline(*steps)


class TrendResidualRegressor(BaseEstimator, RegressorMixin):
    """PROPOSED model (TR-RF): y = trend(x) + forest(x) .

    1. trend   : ridge regression on log-features (+ pairwise interactions). It captures the smooth, global
                 dependence of ALE on network density, iterations, etc. and, unlike trees, it can extrapolate.
    2. residual: a Random Forest is fitted to the out-of-fold residuals of the trend, capturing local
                 non-linear structure the trend misses. Out-of-fold residuals stop the forest from only
                 learning the (too small) in-sample residuals of the trend.
    Prediction = trend(x) + shrink * forest(x).
    """

    def __init__(self, interactions=True, n_estimators=500, min_samples_leaf=2, max_features=1.0,
                 shrink=1.0, oof_folds=5, random_state=0):
        self.interactions = interactions
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.shrink = shrink
        self.oof_folds = oof_folds
        self.random_state = random_state

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        self.trend_ = log_ridge(self.interactions).fit(X, y)
        # out-of-fold trend predictions -> honest residuals for the forest
        oof = np.empty_like(y)
        for tr, va in KFold(self.oof_folds, shuffle=True, random_state=self.random_state).split(X):
            oof[va] = log_ridge(self.interactions).fit(X[tr], y[tr]).predict(X[va])
        self.forest_ = RandomForestRegressor(
            n_estimators=self.n_estimators, min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features, random_state=self.random_state, n_jobs=1,
        ).fit(X, y - oof)
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        return self.trend_.predict(X) + self.shrink * self.forest_.predict(X)


# ---------------------------------------------------------------- tuning helper

def _random_search(est, dist, X, y, cfg, p2, seed):
    rs = RandomizedSearchCV(
        est, dist, n_iter=p2["nested_cv"]["alt_trials"],
        cv=KFold(cfg["cv"]["folds"], shuffle=True, random_state=seed),
        scoring=cfg["cv"]["scoring"], n_jobs=-1, random_state=seed, refit=True,
    )
    return rs.fit(X, y).best_estimator_


# ---------------------------------------------------------------- the zoo

def fit_rf_default(X, y, cfg, p2, seed):
    return rf_pipeline({}, seed).fit(X, y)


def _fit_rf_tuned(name):
    def f(X, y, cfg, p2, seed):
        c = dict(cfg)
        c["budget"] = {"random_search_trials": p2["nested_cv"]["rs_trials"],
                       "bayesian_trials": p2["nested_cv"]["bo_trials"]}
        best = OPTIMIZERS[name](X, y, c, seed)["best_params"]
        return rf_pipeline(best, seed).fit(X, y)
    return f


def fit_et(X, y, cfg, p2, seed):
    return ExtraTreesRegressor(n_estimators=500, random_state=seed, n_jobs=1).fit(X, y)


def fit_gbr(X, y, cfg, p2, seed):
    dist = {
        "n_estimators": randint(50, 501),
        "learning_rate": loguniform(0.01, 0.3),
        "max_depth": randint(2, 6),
        "subsample": uniform(0.6, 0.4),
        "min_samples_leaf": randint(1, 9),
    }
    return _random_search(GradientBoostingRegressor(random_state=seed), dist, X, y, cfg, p2, seed)


def fit_svr(X, y, cfg, p2, seed):
    pipe = Pipeline([("scale", StandardScaler()), ("svr", SVR(kernel="rbf"))])
    dist = {"svr__C": loguniform(1e-1, 1e3), "svr__gamma": loguniform(1e-3, 1e1),
            "svr__epsilon": loguniform(1e-3, 2e-1)}
    return _random_search(pipe, dist, X, y, cfg, p2, seed)


def fit_knn(X, y, cfg, p2, seed):
    pipe = Pipeline([("scale", MinMaxScaler()), ("knn", KNeighborsRegressor())])
    dist = {"knn__n_neighbors": randint(1, 16), "knn__weights": ["uniform", "distance"], "knn__p": [1, 2]}
    return _random_search(pipe, dist, X, y, cfg, p2, seed)


def make_gpr(seed=0):
    kernel = (ConstantKernel(1.0, (1e-3, 1e3)) * RBF(length_scale=np.ones(4), length_scale_bounds=(1e-2, 1e3))
              + WhiteKernel(0.1, (1e-5, 1e1)))
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=5, random_state=seed)
    return Pipeline([("scale", StandardScaler()), ("gp", gp)])


def fit_gpr(X, y, cfg, p2, seed):
    return make_gpr(seed).fit(X, y)


def fit_log_ridge(X, y, cfg, p2, seed):
    return log_ridge(True).fit(X, y)


def fit_tr_rf(X, y, cfg, p2, seed):
    return TrendResidualRegressor(random_state=seed).fit(X, y)


# name -> (fit function, family label used in tables/figures)
MODELS = {
    "RF-Default": (fit_rf_default, "base paper"),
    "RF-GS": (_fit_rf_tuned("GS"), "base paper"),
    "RF-RS": (_fit_rf_tuned("RS"), "base paper"),
    "RF-BO": (_fit_rf_tuned("BO"), "base paper"),
    "ET": (fit_et, "other ensemble"),
    "GBR": (fit_gbr, "other ensemble"),
    "SVR": (fit_svr, "kernel / local"),
    "kNN": (fit_knn, "kernel / local"),
    "GPR": (fit_gpr, "kernel / local"),
    "LogRidge": (fit_log_ridge, "proposed (ablation)"),
    "TR-RF": (fit_tr_rf, "proposed"),
}

# models that are cheap enough to refit many times (no expensive inner search)
UNTUNED = {
    "RF-Default": lambda seed: rf_pipeline({}, seed),
    "ET": lambda seed: ExtraTreesRegressor(n_estimators=500, random_state=seed, n_jobs=1),
    "GPR": make_gpr,
    "LogRidge": lambda seed: log_ridge(True),
    "TR-RF": lambda seed: TrendResidualRegressor(random_state=seed),
}


def fresh(name, seed):
    """A new unfitted copy of an untuned model (used by conformal CV+)."""
    return clone(UNTUNED[name](seed))
