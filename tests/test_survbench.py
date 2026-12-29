import json
from itertools import islice
from pathlib import Path

import numpy as np
import pytest

from survbench.cli import commit_message, record, run
from survbench.data import SPECS, load
from survbench.evaluate import censor_at, evaluate, hide_values
from survbench.models import FAMILIES
from survbench.plan import RELEASES, STUDIES, Release, as_dict, experiment, experiments
from survbench.report import best


@pytest.mark.parametrize("name", SPECS)
def test_data_is_clean_and_has_no_leaking_columns(name):
    X, y = load(name)
    assert len(X) == len(y) and (y["time"] > 0).all() and y["event"].any()
    assert not set(SPECS[name].drop) & set(X.columns)


def test_plan_starts_with_baselines_and_is_reproducible():
    assert experiment(40) == experiment(40)
    grid = RELEASES[0].grid
    first = list(islice(experiments(), len(grid)))
    assert {(e.dataset, e.family) for e in first} == set(grid)
    assert {e.study for e in first} == {"baseline"}
    with pytest.raises(ValueError):
        experiment(0)


def test_plan_never_repeats_a_configuration():
    todo = [as_dict(e) for e in islice(experiments(), 1000)]
    assert [e["number"] for e in todo] == list(range(1, 1001))
    configurations = {str({k: v for k, v in e.items() if k != "number"}) for e in todo}
    assert len(configurations) == 1000


def test_each_day_mixes_the_studies():
    day = list(islice(experiments(), 16, 24))
    assert [e.study for e in day] == list(STUDIES) * 2


def test_stored_results_still_match_the_plan():
    stored = sorted(Path(__file__).parents[1].glob("results/runs/*.json"))
    runs = [json.loads(p.read_text()) for p in stored]
    plan = [as_dict(e) for e in islice(experiments(), max(r["number"] for r in runs))]
    for r in runs:
        todo = plan[r["number"] - 1]
        assert {k: r[k] for k in todo} == todo


def test_the_last_release_offers_everything():
    assert set(RELEASES[-1].datasets) == set(SPECS)
    assert set(RELEASES[-1].families) == set(FAMILIES)
    assert [r.first for r in RELEASES] == sorted({r.first for r in RELEASES})


def test_a_new_release_keeps_old_numbers_and_starts_with_its_baselines():
    small = Release(1, ("gbsg2", "whas500"), ("cox", "rsf"))
    bigger = Release(41, ("gbsg2", "whas500", "veterans"), ("cox", "rsf"))
    before = [as_dict(e) for e in islice(experiments((small,)), 40)]
    after = [as_dict(e) for e in islice(experiments((small, bigger)), 400)]
    assert after[:40] == before
    assert [(e["study"], e["dataset"]) for e in after[40:42]] == [("baseline", "veterans")] * 2
    assert {e["dataset"] for e in after[42:60] if e["study"] != "search"} == {"veterans"}
    unique = {str({k: v for k, v in e.items() if k != "number"}) for e in after}
    assert len(unique) == 400


def test_hidden_values_match_the_share():
    X, _ = load("gbsg2")
    assert hide_values(X, 0.3, seed=1).isna().to_numpy().mean() == pytest.approx(0.3, abs=0.03)
    assert hide_values(X, 0, seed=1) is X


def test_censoring_ends_follow_up():
    _, y = load("veterans")
    cut = censor_at(y, 100.0)
    assert cut["time"].max() <= 100
    assert not cut["event"][y["time"] > 100].any()


@pytest.mark.parametrize("family", FAMILIES)
def test_each_model_beats_chance(family):
    X, y = load("whas500")
    scores = evaluate(X, y, family, FAMILIES[family].default, seed=1)
    assert 0.6 < scores["cv"]["c_index"]["mean"] < 1
    assert 0 < scores["cv"]["ibs"]["mean"] < 0.25


def test_same_seed_gives_same_scores():
    X, y = load("veterans")
    a, b = (evaluate(X, y, "gbsa", FAMILIES["gbsa"].default, seed=3) for _ in range(2))
    assert a == b


def fake(number, mean, study="baseline", family="cox", **more):
    scores = {m: {"mean": mean, "std": 0.02} for m in ("c_index", "ibs")}
    base = {"number": number, "study": study, "dataset": "gbsg2", "family": family}
    return {**base, "params": {}, "cv": scores, "test": {"c_index": 0.5, "ibs": 0.2}, **more}


def test_choice_ignores_the_test_score_and_the_other_studies():
    runs = [
        fake(1, 0.7),
        fake(2, 0.6, test={"c_index": 0.9, "ibs": 0.1}),
        fake(3, 0.8, study="ablation"),
    ]
    assert best(runs, dataset="gbsg2")["number"] == 1


def test_commit_messages_say_what_was_found():
    before = [fake(1, 0.7)]
    assert commit_message(fake(2, 0.71, "search"), before).endswith("new best (+0.0100)")
    assert "best" not in commit_message(fake(2, 0.69, "search"), before)
    text = commit_message(fake(18, 0.65, "ablation", drop="pnodes"), before)
    assert text == "exp 018: cox on gbsg2 without pnodes, C-index 0.650 (-0.050 vs baseline)"


def test_run_and_record(tmp_path):
    for number in (4, 8):
        result = run(number, tmp_path / "run.json")
        assert np.isfinite(result["test"]["c_index"])
        message = record(tmp_path / "run.json", tmp_path)
        assert message.startswith(f"exp {number:03d}: baseline")
    page = (tmp_path / "RESULTS.md").read_text()
    assert "Cox elastic net" in page and (tmp_path / "results" / "progress.png").exists()
