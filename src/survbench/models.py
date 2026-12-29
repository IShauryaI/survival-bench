"""Model families and their search spaces."""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sksurv.ensemble import GradientBoostingSurvivalAnalysis, RandomSurvivalForest
from sksurv.linear_model import CoxnetSurvivalAnalysis, CoxPHSurvivalAnalysis


@dataclass(frozen=True)
class Family:
    title: str
    build: Callable[[dict, int], object]
    default: dict
    sample: Callable[[np.random.Generator], dict] = field(repr=False)


def _log_uniform(rng: np.random.Generator, low: float, high: float) -> float:
    return float(f"{np.exp(rng.uniform(np.log(low), np.log(high))):.3g}")


FAMILIES = {
    "cox": Family(
        "Cox PH (ridge)",
        lambda p, seed: CoxPHSurvivalAnalysis(alpha=p["alpha"]),
        {"alpha": 0.1},
        lambda rng: {"alpha": _log_uniform(rng, 1e-3, 1e3)},
    ),
    "coxnet": Family(
        "Cox elastic net",
        lambda p, seed: CoxnetSurvivalAnalysis(
            alphas=[p["alpha"]], l1_ratio=p["l1_ratio"], fit_baseline_model=True
        ),
        {"alpha": 0.01, "l1_ratio": 0.5},
        lambda rng: {
            "alpha": _log_uniform(rng, 1e-4, 1e-1),
            "l1_ratio": round(float(rng.uniform(0.05, 1.0)), 2),
        },
    ),
    "rsf": Family(
        "Random survival forest",
        lambda p, seed: RandomSurvivalForest(random_state=seed, n_jobs=-1, **p),
        {"n_estimators": 100, "min_samples_leaf": 0.03, "max_features": "sqrt"},
        lambda rng: {
            "n_estimators": int(rng.choice([100, 150, 200])),
            "min_samples_leaf": _log_uniform(rng, 0.01, 0.12),  # share of the patients
            "max_features": ["sqrt", 0.5, 0.8][rng.integers(3)],
        },
    ),
    "gbsa": Family(
        "Gradient boosted Cox",
        lambda p, seed: GradientBoostingSurvivalAnalysis(random_state=seed, **p),
        {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 2, "subsample": 0.8},
        lambda rng: {
            "n_estimators": int(rng.choice([50, 100, 150, 200])),
            "learning_rate": _log_uniform(rng, 0.02, 0.3),
            "max_depth": int(rng.integers(1, 4)),
            "subsample": round(float(rng.uniform(0.5, 1.0)), 2),
        },
    ),
}


def make_model(family: str, params: dict, X: pd.DataFrame, seed: int) -> Pipeline:
    """Preprocessing sits inside the pipeline, so each fold is fitted on its own training part."""
    text = [c for c in X.columns if X[c].dtype == object]
    numeric = [c for c in X.columns if c not in text]
    prepare = ColumnTransformer(
        [
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            (
                "cat",
                make_pipeline(
                    SimpleImputer(strategy="most_frequent"),
                    OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
                ),
                text,
            ),
        ]
    )
    return Pipeline([("prepare", prepare), ("model", FAMILIES[family].build(params, seed))])
