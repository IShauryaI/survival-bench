"""Run one experiment, or add its result to the repository and rebuild the results page."""

import argparse
import json
from pathlib import Path

from .data import load
from .evaluate import evaluate
from .plan import as_dict, experiment
from .report import best, c_index, change, progress_chart, read_runs, results_markdown


def commit_message(run: dict, before: list[dict]) -> str:
    where, score = f"{run['family']} on {run['dataset']}", run["cv"]["c_index"]
    delta = change(run, before)
    versus = "" if delta is None else f" ({delta:+.3f} vs baseline)"
    head = f"exp {run['number']:03d}: "
    if run["study"] == "ablation":
        return f"{head}{where} without {run['drop']}, C-index {score['mean']:.3f}{versus}"
    if run["study"] == "learning":
        share = f"{run['train_share']:.0%} of the training patients"
        return f"{head}{where} with {share}, C-index {score['mean']:.3f}{versus}"
    if run["study"] == "missing":
        share = f"{run['missing_share']:.0%} missing values"
        return f"{head}{where} with {share}, C-index {score['mean']:.3f}{versus}"
    leader = best(before, dataset=run["dataset"])
    gain = c_index(run) - c_index(leader) if leader else 0
    note = f", new best (+{gain:.4f})" if gain > 0 else ""
    kind = "tune" if run["study"] == "search" else "baseline"
    return f"{head}{kind} {where}, C-index {score['mean']:.3f} ± {score['std']:.3f}{note}"


def run(number: int, out: Path) -> dict:
    todo = as_dict(experiment(number))
    X, y = load(todo["dataset"])
    options = {k: todo[k] for k in ("family", "params", "drop", "train_share", "missing_share")}
    # Studies share the seed of their baseline, so that only the studied thing differs.
    result = {**todo, **evaluate(X, y, seed=1, **options)}
    out.write_text(json.dumps(result, indent=2) + "\n")
    return result


def record(file: Path | None, root: Path) -> str:
    """Store a result, if there is one, and rebuild the page. Returns the commit message."""
    folder, message = root / "results" / "runs", "Rebuild results"
    folder.mkdir(parents=True, exist_ok=True)
    if file:
        result = json.loads(file.read_text())
        message = commit_message(result, read_runs(folder))
        (folder / f"{result['number']:04d}.json").write_text(file.read_text())
    runs = read_runs(folder)
    (root / "RESULTS.md").write_text(results_markdown(runs))
    progress_chart(runs, root / "results" / "progress.png")
    return message


def main() -> None:
    parser = argparse.ArgumentParser(prog="survbench", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("run", help="run an experiment by its number")
    one.add_argument("number", type=int)
    one.add_argument("--out", type=Path, default=Path("run.json"))
    two = commands.add_parser("record", help="add a result and rebuild RESULTS.md")
    two.add_argument("file", type=Path, nargs="?")
    two.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    if args.command == "run":
        print(json.dumps(run(args.number, args.out), indent=2))
    else:
        print(record(args.file, args.root))
