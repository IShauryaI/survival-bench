"""Write RESULTS.md and the progress chart from the stored runs."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .data import SPECS
from .models import FAMILIES


def read_runs(folder: Path) -> list[dict]:
    return sorted(
        (json.loads(p.read_text()) for p in folder.glob("*.json")), key=lambda r: r["number"]
    )


def c_index(run: dict) -> float:
    return run["cv"]["c_index"]["mean"]


def best(runs: list[dict], **match) -> dict | None:
    """The tuned or default run with the highest CV C-index. The earliest one wins a tie."""
    found = [
        r
        for r in runs
        if r["study"] in ("baseline", "search") and all(r[k] == v for k, v in match.items())
    ]
    return max(found, key=lambda r: (c_index(r), -r["number"])) if found else None


def change(run: dict, runs: list[dict]) -> float | None:
    """C-index of a run minus that of the baseline with the same dataset, model and folds."""
    for r in runs:
        if r["study"] == "baseline" and all(r[k] == run[k] for k in ("dataset", "family")):
            return round(c_index(run) - c_index(r), 3) + 0.0  # no "-0.000"
    return None


def _study_tables(runs: list[dict]) -> list[str]:
    parts = (
        ("ablation", "Which variables matter", "Without", lambda r: f"`{r['drop']}`"),
        (
            "learning",
            "How many patients are needed",
            "Training patients",
            lambda r: f"{r['train_share']:.0%}",
        ),
        (
            "missing",
            "How missing values hurt",
            "Values missing",
            lambda r: f"{r['missing_share']:.0%}",
        ),
    )
    lines = []
    for study, title, column, value in parts:
        rows = [(change(r, runs), r) for r in runs if r["study"] == study]
        rows = sorted((x for x in rows if x[0] is not None), key=lambda x: (x[0], x[1]["number"]))
        if not rows:
            continue
        lines += [
            "",
            f"## {title}",
            "",
            "Change in CV C-index against the same model with all data. Largest drop first.",
            "",
            f"| Dataset | Model | {column} | CV C-index | Change | Exp |",
            "|---|---|---|---|---|---|",
        ]
        lines += [
            f"| {r['dataset']} | {FAMILIES[r['family']].title} | {value(r)} "
            f"| {c_index(r):.3f} | {delta:+.3f} | {r['number']} |"
            for delta, r in rows
        ]
    return lines


def _params(run: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in run["params"].items())


def results_markdown(runs: list[dict]) -> str:
    lines = [
        "# Results",
        "",
        f"{len(runs)} experiments. Models are ranked by cross-validated C-index (higher is better).",
        "The test columns come from patients that were never used to choose a model.",
        "IBS is the integrated Brier score (lower is better).",
        "",
        "![Best C-index so far](results/progress.png)",
    ]
    for dataset, spec in SPECS.items():
        rows = [r for f in FAMILIES if (r := best(runs, dataset=dataset, family=f))]
        if not rows:
            continue
        rows.sort(key=c_index, reverse=True)
        lines += [
            "",
            f"## {dataset}: {spec.title}",
            "",
            "| Model | CV C-index | CV IBS | Test C-index | Test IBS | Best parameters | Exp |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in rows:
            c, b, t = r["cv"]["c_index"], r["cv"]["ibs"], r["test"]
            lines.append(
                f"| {FAMILIES[r['family']].title} | {c['mean']:.3f} ± {c['std']:.3f} "
                f"| {b['mean']:.3f} | {t['c_index']:.3f} | {t['ibs']:.3f} "
                f"| `{_params(r)}` | {r['number']} |"
            )
    return "\n".join(lines + _study_tables(runs)) + "\n"


def progress_chart(runs: list[dict], path: Path) -> None:
    figure, axis = plt.subplots(figsize=(8, 4))
    for dataset in SPECS:
        mine = [r for r in runs if r["dataset"] == dataset and r["study"] in ("baseline", "search")]
        if mine:
            top = [max(c_index(r) for r in mine[: k + 1]) for k in range(len(mine))]
            axis.step(
                [r["number"] for r in mine], top, where="post", marker="o", ms=4, label=dataset
            )
    axis.set(xlabel="Experiment", ylabel="Best CV C-index so far")
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, ncols=4, loc="upper center", bbox_to_anchor=(0.5, 1.14))
    figure.tight_layout()
    figure.savefig(path, dpi=140, metadata={"Software": None})
    plt.close(figure)
