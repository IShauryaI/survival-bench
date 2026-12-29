# survival-bench

A reproducible benchmark of survival models on public clinical datasets. It asks how well a model
can rank patients by risk when many of them leave the study before the event is seen (censoring).

Current numbers: **[RESULTS.md](RESULTS.md)**

![Best C-index so far](results/progress.png)

## What it compares

| Dataset | Patients | Event |
|---|---|---|
| `flchain` | 7,871 | death, by serum free light chain level |
| `gbsg2` | 686 | breast cancer recurrence |
| `whas500` | 500 | death after a heart attack |
| `veterans` | 137 | death from lung cancer |

Models: ridge Cox, elastic net Cox, random survival forest and gradient boosted Cox.

## The studies

Experiments 1 to 16 are baselines. After that four studies take turns, and no configuration comes
up twice:

- **search**: do other hyperparameters rank patients better?
- **ablation**: how much does the score drop without one clinical variable?
- **learning**: how good is the model with 25%, 50% or 75% of the training patients?
- **missing**: how well does it cope when 10%, 30% or 50% of the values are missing?

## How it is measured

- **C-index** weighted for censoring (Uno), and the **integrated Brier score**.
- 5-fold cross-validation chooses. A fixed 20% of patients is held out and only reported.
- Imputation, scaling and encoding are fitted inside each fold.
- Two columns are removed because they leak: the cause of death in `flchain` and the length of the
  hospital stay in `whas500`.

Limits: the datasets are small to medium, folds differ by 0.01 to 0.08 in C-index, so small gaps
between models are not meaningful. This is a methods benchmark, not a clinical tool.

## Run it

```bash
pip install -e ".[dev]"
survbench run 17        # one experiment, written to run.json
survbench record run.json   # add it to results/ and rebuild RESULTS.md
pytest
```

The **Run experiment** workflow (GitHub Actions, started by hand) does the same: it runs the next
experiment and commits the result with its score.

Data comes with [scikit-survival](https://scikit-survival.readthedocs.io).
