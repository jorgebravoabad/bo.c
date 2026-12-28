# bo.c

Next-experiment Bayesian optimization in one C file. No dependencies beyond the C standard library.

```
cc -O2 -o bo bo.c -lm
./bo -i entry example.csv
```

`example.csv` is the direct arylation table from the EDBO repository with 12 of its 1,728 yields kept and the rest blanked out.

Input is a CSV table. Rows with a value in the objective column are measurements; rows where it is empty are experiments you could run. Text columns are one-hot encoded, numeric columns are scaled to [0,1]. Output is the candidate row with the highest expected improvement.

| Option | Meaning |
|---|---|
| `-y NAME` | objective column (default: last column) |
| `-i NAME` | ignore a column, e.g. an ID (repeatable) |
| `-b N` | suggest a batch of N experiments (kriging believer) |
| `--min` | minimize instead of maximize |
| `--dump` | print mean, std and EI for every candidate as CSV |

## Model

Gaussian process on standardized y with an isotropic Matern-5/2 kernel and homoscedastic noise, fitted by exact maximum marginal likelihood (signal variance in closed form; lengthscale and noise ratio by grid plus pattern search, fully deterministic). Acquisition is expected improvement. When the fit finds no structure in the data, which is common with about ten points, it suggests the untested neighbour of the best result and says so.

## Validation

Data: the three fully measured reaction tables from the EDBO repository (Shields et al., Nature 2021): direct arylation (1,728 reactions), Suzuki (3,696), aryl amination (3,955).

**Against scikit-learn** (`validate_parity.py`, direct arylation, 40 random subsets of 10 to 160 measurements, same model in `GaussianProcessRegressor` with 25 optimizer restarts):

- In the 33 cases where the data support a model, bo.c picks the same next experiment 33/33 times, with identical top-10 lists. Predictions differ by at most 0.006 yield points (mean) and 0.004 (std).
- Log marginal likelihood matches to a median of 4e-7; the largest gap is 3e-4.
- In the other 7 cases the likelihood is flat (no structure). The fit is then not unique, so the two implementations need not agree; they pick the same experiment in 5 of 7.

**Closed loop** (`benchmark.py`, 10 random starting measurements, then 40 suggested experiments, 100 seeds):

| Dataset | Mean best yield, random | Mean best yield, bo.c | Runs reaching the top 1%, random | bo.c |
|---|---|---|---|---|
| Direct arylation | 87.3 | 97.4 | 36/100 | 82/100 |
| Suzuki | 95.3 | 98.6 | 31/100 | 95/100 |
| Aryl amination | 90.7 | 97.0 | 34/100 | 86/100 |

On direct arylation, the scikit-learn model run in the same loop over 20 seeds reaches a mean best yield of 98.1 (18/20 in the top 1%); bo.c on the same seeds reaches 97.7 (17/20).

To reproduce, clone https://github.com/b-shields/edbo (MIT license) for the full tables, then:

```
python validate_parity.py edbo/experiments/data/direct_arylation/experiment_index.csv ./bo /tmp/parity.csv
python benchmark.py edbo/experiments/data/direct_arylation/experiment_index.csv ./bo /tmp random,bo.c,sklearn 100
```

The scripts need numpy, scipy and scikit-learn.

**Memory safety**: clean under AddressSanitizer and UndefinedBehaviorSanitizer on normal runs, batch mode and malformed inputs. Compiles without warnings with `-std=c99 -Wall -Wextra -pedantic`.

**Speed**: 0.01 s with 30 measurements, 0.05 s with 100, 1.1 s with 300 (1,700 candidates, one core).

## Limits

- Cost grows as n^3; intended for tens to a few hundred measurements.
- One isotropic lengthscale, no per-column relevance, no hyperparameter priors.
- Categorical columns are one-hot encoded; no chemical descriptors.
- Single objective, no constraints.
- Not compared against BoTorch.

MIT license.
