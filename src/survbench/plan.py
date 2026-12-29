"""Turn an experiment number into a question. The same number always gives the same one.

Each release starts with baselines: the default of each new model and dataset pair. After that
the four studies take turns, and no configuration ever comes up twice:

search      do other hyperparameters rank patients better?
ablation    how much does the score drop without one clinical variable?
learning    how good is the model with only a part of the training patients?
missing     how well does it cope when a part of the values is missing?

To add a dataset or a model, append a release. Never edit an older one, because the numbers of
the stored results depend on it.
"""

import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from itertools import chain, count, islice

import numpy as np

from .data import load
from .models import FAMILIES

STUDIES = ("search", "ablation", "learning", "missing")


@dataclass(frozen=True)
class Release:
    first: int  # number of its first experiment, higher than any number that has been run
    datasets: tuple[str, ...]  # everything available from here on, not only what is new
    families: tuple[str, ...]

    @property
    def grid(self) -> list[tuple[str, str]]:
        return [(dataset, family) for family in self.families for dataset in self.datasets]


RELEASES = (
    Release(1, ("flchain", "gbsg2", "whas500", "veterans"), ("cox", "coxnet", "rsf", "gbsa")),
)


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


def _fixed_studies(pairs: list[tuple[str, str]], release: int) -> dict[str, Iterator[dict]]:
    ablation = [
        {"dataset": d, "family": f, "drop": c} for d, f in pairs for c in load(d)[0].columns
    ]
    learning = [
        {"dataset": d, "family": f, "train_share": s} for d, f in pairs for s in (0.25, 0.5, 0.75)
    ]
    missing = [
        {"dataset": d, "family": f, "missing_share": s} for d, f in pairs for s in (0.1, 0.3, 0.5)
    ]
    return {
        "ablation": iter(_shuffled(ablation, 3 * release + 1)),
        "learning": iter(_shuffled(learning, 3 * release + 2)),
        "missing": iter(_shuffled(missing, 3 * release + 3)),
    }


def _search(number: int, grid: list[tuple[str, str]], seen: set[str]) -> dict:
    rng = np.random.default_rng(number)
    while True:
        dataset, family = grid[rng.integers(len(grid))]
        choice = {"dataset": dataset, "family": family, "params": FAMILIES[family].sample(rng)}
        key = json.dumps(choice, sort_keys=True)
        if key not in seen:
            seen.add(key)
            return choice


def experiments(releases: tuple[Release, ...] = RELEASES) -> Iterator[Experiment]:
    fixed: dict[str, Iterator[dict]] = {}
    known: set[tuple[str, str]] = set()
    seen: set[str] = set()
    for index, release in enumerate(releases):
        last = releases[index + 1].first - 1 if index + 1 < len(releases) else None
        new = [pair for pair in release.grid if pair not in known]
        known |= set(new)
        # The new pairs go first. What the older releases had left follows.
        fresh = _fixed_studies(new, index)
        fixed = {study: chain(fresh[study], fixed.get(study, ())) for study in fresh}
        for number in count(release.first):
            if last is not None and number > last:
                break
            place = number - release.first
            if place < len(new):
                dataset, family = new[place]
                params = dict(FAMILIES[family].default)
                yield Experiment(number, "baseline", dataset, family, params)
                continue
            study = STUDIES[(place - len(new)) % len(STUDIES)]
            choice = next(fixed[study], None) if study in fixed else None
            if choice is None:  # the list of this study is used up
                yield Experiment(number, "search", **_search(number, release.grid, seen))
            else:
                params = dict(FAMILIES[choice["family"]].default)
                yield Experiment(number, study, params=params, **choice)


def experiment(number: int) -> Experiment:
    if number < 1:
        raise ValueError("experiment numbers start at 1")
    return next(islice(experiments(), number - 1, None))


def as_dict(todo: Experiment) -> dict:
    return asdict(todo)
