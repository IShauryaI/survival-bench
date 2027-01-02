# Results

20 experiments. Models are ranked by cross-validated C-index (higher is better).
The test columns come from patients that were never used to choose a model.
IBS is the integrated Brier score (lower is better).

![Best C-index so far](results/progress.png)

## flchain: Serum free light chain, mortality

| Model | CV C-index | CV IBS | Test C-index | Test IBS | Best parameters | Exp |
|---|---|---|---|---|---|---|
| Gradient boosted Cox | 0.796 ± 0.016 | 0.087 | 0.789 | 0.089 | `n_estimators=100, learning_rate=0.1, max_depth=2, subsample=0.8` | 13 |
| Cox PH (ridge) | 0.796 ± 0.015 | 0.087 | 0.791 | 0.089 | `alpha=0.1` | 1 |
| Cox elastic net | 0.795 ± 0.015 | 0.087 | 0.791 | 0.089 | `alpha=0.01, l1_ratio=0.5` | 5 |
| Random survival forest | 0.785 ± 0.016 | 0.092 | 0.786 | 0.093 | `n_estimators=100, min_samples_leaf=0.03, max_features=sqrt` | 9 |

## gbsg2: German Breast Cancer Study Group 2, recurrence

| Model | CV C-index | CV IBS | Test C-index | Test IBS | Best parameters | Exp |
|---|---|---|---|---|---|---|
| Gradient boosted Cox | 0.676 ± 0.023 | 0.158 | 0.726 | 0.149 | `n_estimators=100, learning_rate=0.1, max_depth=2, subsample=0.8` | 14 |
| Random survival forest | 0.675 ± 0.025 | 0.159 | 0.694 | 0.155 | `n_estimators=100, min_samples_leaf=0.03, max_features=sqrt` | 10 |
| Cox PH (ridge) | 0.651 ± 0.025 | 0.164 | 0.730 | 0.155 | `alpha=0.1` | 2 |
| Cox elastic net | 0.649 ± 0.029 | 0.164 | 0.725 | 0.157 | `alpha=0.01, l1_ratio=0.5` | 6 |

## whas500: Worcester Heart Attack Study, mortality

| Model | CV C-index | CV IBS | Test C-index | Test IBS | Best parameters | Exp |
|---|---|---|---|---|---|---|
| Cox elastic net | 0.781 ± 0.026 | 0.147 | 0.732 | 0.148 | `alpha=0.01, l1_ratio=0.5` | 7 |
| Cox PH (ridge) | 0.779 ± 0.026 | 0.148 | 0.733 | 0.146 | `alpha=0.1` | 3 |
| Gradient boosted Cox | 0.771 ± 0.029 | 0.151 | 0.751 | 0.147 | `n_estimators=100, learning_rate=0.1, max_depth=2, subsample=0.8` | 15 |
| Random survival forest | 0.770 ± 0.019 | 0.153 | 0.735 | 0.149 | `n_estimators=100, min_samples_leaf=0.03, max_features=sqrt` | 11 |

## veterans: Veterans lung cancer trial, mortality

| Model | CV C-index | CV IBS | Test C-index | Test IBS | Best parameters | Exp |
|---|---|---|---|---|---|---|
| Cox elastic net | 0.709 ± 0.050 | 0.175 | 0.715 | 0.151 | `alpha=0.01, l1_ratio=0.5` | 8 |
| Random survival forest | 0.705 ± 0.059 | 0.184 | 0.736 | 0.155 | `n_estimators=200, min_samples_leaf=0.0149, max_features=0.5` | 17 |
| Cox PH (ridge) | 0.704 ± 0.052 | 0.177 | 0.709 | 0.155 | `alpha=0.1` | 4 |
| Gradient boosted Cox | 0.648 ± 0.061 | 0.219 | 0.686 | 0.164 | `n_estimators=100, learning_rate=0.1, max_depth=2, subsample=0.8` | 16 |

## Which variables matter

Change in CV C-index against the same model with all data. Largest drop first.

| Dataset | Model | Without | CV C-index | Change | Exp |
|---|---|---|---|---|---|
| gbsg2 | Cox elastic net | `age` | 0.649 | +0.000 | 18 |

## How many patients are needed

Change in CV C-index against the same model with all data. Largest drop first.

| Dataset | Model | Training patients | CV C-index | Change | Exp |
|---|---|---|---|---|---|
| flchain | Random survival forest | 75% | 0.784 | -0.001 | 19 |

## How missing values hurt

Change in CV C-index against the same model with all data. Largest drop first.

| Dataset | Model | Values missing | CV C-index | Change | Exp |
|---|---|---|---|---|---|
| veterans | Cox elastic net | 30% | 0.648 | -0.061 | 20 |
