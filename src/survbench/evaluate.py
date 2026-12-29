"""Cross-validation and a held-out test score with censoring-aware metrics."""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sksurv.metrics import concordance_index_ipcw, integrated_brier_score
from sksurv.util import Surv

from .models import make_model

SPLIT_SEED = 2026  # fixed, so that all experiments see the same patients
FOLDS = 5


def horizon(y: np.ndarray) -> float:
    """Scores stop at the 80th percentile of follow-up, where enough patients are still at risk."""
    return float(np.quantile(y["time"], 0.8))


def censor_at(y: np.ndarray, end: float) -> np.ndarray:
    """End the follow-up of all patients at `end`."""
    late = y["time"] > end
    return Surv.from_arrays(y["event"] & ~late, np.where(late, end, y["time"]))


def score(model, X_train, y_train, X_test, y_test, end: float) -> dict[str, float]:
    model.fit(X_train, y_train)
    known, truth = censor_at(y_train, end), censor_at(y_test, end)
    c_index = concordance_index_ipcw(known, truth, model.predict(X_test), tau=end)[0]
    events = truth["time"][truth["event"]]
    grid = np.unique(np.quantile(events, np.linspace(0.1, 0.9, 25)))
    curves = np.vstack([curve(grid) for curve in model.predict_survival_function(X_test)])
    return {
        "c_index": float(c_index),
        "ibs": float(integrated_brier_score(known, truth, curves, grid)),
    }


def hide_values(X: pd.DataFrame, share: float, seed: int) -> pd.DataFrame:
    """Remove a random share of all values. The pipeline then has to fill the gaps."""
    if share == 0:
        return X
    return X.mask(np.random.default_rng(seed).random(X.shape) < share)


def _summary(scores: list[dict], name: str) -> dict[str, float]:
    values = [s[name] for s in scores]
    return {
        "mean": round(float(np.mean(values)), 4),
        "std": round(float(np.std(values, ddof=1)), 4),
    }


def evaluate(
    X: pd.DataFrame,
    y: np.ndarray,
    family: str,
    params: dict,
    seed: int,
    drop: str | None = None,
    train_share: float = 1.0,
    missing_share: float = 0.0,
) -> dict:
    """Choose by `cv`. `test` is only for reporting and is never used to pick a model."""
    train, test = train_test_split(
        np.arange(len(X)), test_size=0.2, stratify=y["event"], random_state=SPLIT_SEED
    )
    if drop:
        X = X.drop(columns=drop)
    X = hide_values(X, missing_share, seed)
    end = horizon(y[train])
    folds = StratifiedKFold(FOLDS, shuffle=True, random_state=SPLIT_SEED)
    scores = []
    for fit, check in folds.split(train, y["event"][train]):
        a, b = train[fit], train[check]
        if train_share < 1:
            a, _ = train_test_split(
                a, train_size=train_share, stratify=y["event"][a], random_state=seed
            )
        model = make_model(family, params, X, seed)
        scores.append(score(model, X.iloc[a], y[a], X.iloc[b], y[b], end))
    result = {"cv": {name: _summary(scores, name) for name in ("c_index", "ibs")}}
    if not drop and train_share == 1 and missing_share == 0:
        model = make_model(family, params, X, seed)
        final = score(model, X.iloc[train], y[train], X.iloc[test], y[test], end)
        result["test"] = {name: round(value, 4) for name, value in final.items()}
    return result
