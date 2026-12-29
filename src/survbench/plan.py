"""Turn an experiment number into a question. The same number always gives the same one.

Numbers 1 to 16 are baselines: the default of each model on each dataset. After that the four
studies take turns, and no configuration ever comes up twice:

search      do other hyperparameters rank patients better?
ablation    how much does the score drop without one clinical variable?
learning    how good is the model with only a part of the training patients?
missing     how well does it cope when a part of the values is missing?
"""

import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from itertools import islice

import numpy as np

from .data import SPECS, load
from .models import FAMILIES

GRID = [(dataset, family) for family in FAMILIES for dataset in SPECS]
STUDIES = ("search", "ablation", "learning", "missing")


@dataclass(frozen=True)
class Experiment:
    number: int
    study: str
    dataset: str
    family: str
    params: dict
    drop: str | None = None
    train_share: float = 1.0
    missing_share: float = 0.0


def _shuffled(items: list, seed: int) -> list:
    return [items[i] for i in np.random.default_rng(seed).permutation(len(items))]


def _fixed_studies() -> dict[str, Iterator[dict]]:
    ablation = [{"dataset": d, "family": f, "drop": c} for d, f in GRID for c in load(d)[0].columns]
    learning = [
        {"dataset": d, "family": f, "train_share": s} for d, f in GRID for s in (0.25, 0.5, 0.75)
    ]
    missing = [
        {"dataset": d, "family": f, "missing_share": s} for d, f in GRID for s in (0.1, 0.3, 0.5)
    ]
    return {
        "ablation": iter(_shuffled(ablation, 1)),
        "learning": iter(_shuffled(learning, 2)),
        "missing": iter(_shuffled(missing, 3)),
    }


def _search(number: int, seen: set[str]) -> dict:
    rng = np.random.default_rng(number)
    while True:
        dataset, family = GRID[rng.integers(len(GRID))]
        choice = {"dataset": dataset, "family": family, "params": FAMILIES[family].sample(rng)}
        key = json.dumps(choice, sort_keys=True)
        if key not in seen:
            seen.add(key)
            return choice


def experiments() -> Iterator[Experiment]:
    for number, (dataset, family) in enumerate(GRID, start=1):
        yield Experiment(number, "baseline", dataset, family, dict(FAMILIES[family].default))
    fixed, seen, number = _fixed_studies(), set(), len(GRID)
    while True:
        for study in STUDIES:
            number += 1
            choice = next(fixed[study], None) if study in fixed else None
            if choice is None:  # the list of this study is used up
                yield Experiment(number, "search", **_search(number, seen))
            else:
                params = dict(FAMILIES[choice["family"]].default)
                yield Experiment(number, study, params=params, **choice)


def experiment(number: int) -> Experiment:
    if number < 1:
        raise ValueError("experiment numbers start at 1")
    return next(islice(experiments(), number - 1, None))


def as_dict(todo: Experiment) -> dict:
    return asdict(todo)
