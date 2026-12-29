"""Load the clinical datasets that ship with scikit-survival, cleaned and leak-free."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sksurv import datasets
from sksurv.util import Surv


@dataclass(frozen=True)
class Spec:
    loader: str
    title: str
    drop: tuple[str, ...] = ()
    time_unit: float = 1.0  # divide the raw time by this


SPECS = {
    # `chapter` is the cause of death, so it is only known after the event.
    # Days are grouped into months to keep the risk tables small.
    "flchain": Spec("load_flchain", "Serum free light chain, mortality", ("chapter",), 30.4375),
    "gbsg2": Spec("load_gbsg2", "German Breast Cancer Study Group 2, recurrence"),
    # `los` is the length of the hospital stay, unknown at admission.
    "whas500": Spec("load_whas500", "Worcester Heart Attack Study, mortality", ("los",)),
    "veterans": Spec("load_veterans_lung_cancer", "Veterans lung cancer trial, mortality"),
}


def load(name: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Return the features and a structured array with `event` and `time`."""
    spec = SPECS[name]
    X, y = getattr(datasets, spec.loader)()
    event_field, time_field = y.dtype.names
    time = y[time_field].astype(float) / spec.time_unit
    if spec.time_unit != 1.0:
        time = np.ceil(time)
    keep = time > 0
    X = X.drop(columns=list(spec.drop)).loc[keep].reset_index(drop=True)
    for column in X.columns:
        # Some numeric columns are stored as text or categories of digits.
        numbers = pd.to_numeric(X[column].astype("object"), errors="coerce")
        if numbers.notna().sum() == X[column].notna().sum():
            X[column] = numbers.astype(float)
        else:
            X[column] = X[column].astype("object")
    return X, Surv.from_arrays(y[event_field].astype(bool)[keep], time[keep])
