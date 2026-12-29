# survival-bench

A reproducible benchmark of survival models on public clinical datasets. It asks how well a model
can rank patients by risk when many of them leave the study before the event is seen (censoring).

Current numbers: **[RESULTS.md](RESULTS.md)**

![Best C-index so far](results/progress.png)

## What I found

*From the first 17 experiments. I will update this as more results come in.*

**The simple Cox models are hard to beat.** On three of the four datasets, a Cox model is the best
or ties for the best. On `flchain`, the largest one, gradient boosting and Cox both reach a C-index
of 0.796. More patients did not help the complex models pull ahead there.

**Tree models look better on breast cancer, but I do not trust it yet.** On `gbsg2`, boosting and
the random forest score about 0.675 against 0.651 for Cox. That gap is about as big as the normal
spread between folds. On the held-out patients it disappears: Cox gets 0.730 and boosting 0.726.

**Boosting struggles with few patients.** On `veterans`, with only 137 patients, it has the lowest
score of all (0.648) while elastic net Cox reaches 0.709.

**Tuning has not paid off so far.** The one tuned forest I have run on `veterans` went from 0.700 to
0.705. The spread between folds is 0.059, so this is noise and not progress.

My takeaway for now is to start with Cox and only move to a complex model if it wins by more than
the spread between folds and also on the held-out patients. Next I want to see which clinical
variables matter most and how fast each model breaks down when values are missing.

## What it compares

| Dataset | Patients | Event |
|---|---|---|
| `flchain` | 7,871 | death, by serum free light chain level |
| `gbsg2` | 686 | breast cancer recurrence |
| `whas500` | 500 | death after a heart attack |
| `veterans` | 137 | death from lung cancer |

Models: ridge Cox, elastic net Cox, random survival forest and gradient boosted Cox.

## The studies

Each model and dataset pair starts with a baseline. After that four studies take turns, and no
configuration comes up twice:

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

## Adding a dataset or a model

1. Describe the dataset in `data.py` or the model in `models.py`. Drop every column that is only
   known after the event.
2. Append a `Release` to `RELEASES` in `plan.py`. Its `first` number must be higher than any
   experiment that has been run, so that the old numbers keep their meaning.
3. Run `pytest`. One test checks that all stored results still match the plan.

The new pairs get their baselines first and then go through the four studies.

Data comes with [scikit-survival](https://scikit-survival.readthedocs.io).
