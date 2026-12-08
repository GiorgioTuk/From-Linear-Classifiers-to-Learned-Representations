# From Linear Classifiers to Learned Representations

Machine Learning homework, 2026.

Logistic regression and a one-hidden-layer ReLU network are implemented from scratch in
NumPy (forward pass, gradients and full-batch gradient descent) and compared with a linear
SVM baseline (`sklearn.svm.SVC(kernel="linear")`) on three 2-D binary classification
datasets (`linear`, `xor`, `circles`), with and without handcrafted nonlinear features.

**Report:** [`report/report.pdf`](report/report.pdf) (6 pages): the question, the protocol,
the results and their discussion. Every table and figure in it comes from
`results_reference/`, the results of the submitted run.

## Reproducing the results

From the project folder (the one that contains `main.py`), with the packages below installed:

```bash
python main.py
```

This single command runs the whole experiment and writes every result to `current_results/`
(created by the first run, rewritten by every run). It takes no
arguments and needs no manual edits or interactive choices: every hyperparameter is selected
automatically on the validation split, and the data is included in `data/`. A full run takes
about 35 seconds on the machine described below. The setup commands for each operating
system are listed below.

The results of the submitted run, used in the report, are in `results_reference/`.
`main.py` never writes to that folder, so running it cannot overwrite them; to compare a
new run with them, see
[Checking a run against the submitted results](#checking-a-run-against-the-submitted-results).

### Setup

Python 3.10 or newer (check with `python3 --version` on Linux and macOS, `py --version` on
Windows). Create a virtual environment, activate it, install the packages and run. Only the
first two commands differ between operating systems.

**Linux and macOS** (bash or zsh):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

**Windows** (PowerShell):

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

In the Windows Command Prompt (`cmd.exe`) the activation command is
`.venv\Scripts\activate.bat`. If PowerShell refuses to run the activation script, allow it
for the current window only with `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned`.
On macOS, the `python3` installed with the Xcode Command Line Tools can be older than 3.10;
in that case install a newer Python from python.org or Homebrew.

Once the environment is active, `python` and `pip` refer to the environment on every
system, so all the other commands in this README are the same on Linux, macOS and Windows.

`requirements.txt` accepts any reasonably recent version of each package. To install the
exact versions used for the submitted results (Python 3.12 or newer), use
`pip install -r requirements-lock.txt` instead.

### Packages

| Package | Used for |
|---|---|
| `numpy` | data handling, both hand-written models, their gradients and the training loop |
| `matplotlib` | the report figures |
| `scikit-learn` | only `sklearn.svm.SVC` for the linear SVM baseline (it installs `scipy`, `joblib` and `threadpoolctl`) |

Everything else comes from the Python standard library.

## Environment of the submitted results

| Item | Value |
|---|---|
| Machine | AMD Ryzen 5 9600X (6 cores, 12 threads), 32 GB of RAM, x86_64 |
| Operating system | Ubuntu 26.04.1 LTS, Linux kernel 7.0.0-44-generic |
| Python | CPython 3.14.4 |
| Packages | numpy 2.5.5, matplotlib 3.11.2, scikit-learn 1.9.1, scipy 1.18.1 (full list in `requirements-lock.txt`) |
| Run time | about 35 s wall-clock for `python main.py`: about 24 s to train the 60 models, about 11 s to draw the figures |
| Also tested on | Windows on the same machine, and macOS on an Apple M1 (arm64), both with Python 3.14.4: `python main.py` runs to completion with the commands in [Setup](#setup) |

Every run also writes `current_results/environment.json` with the Python and package versions,
the operating system, the number of CPUs, the command, the seeds and the total run time of that
run; `results_reference/environment.json` is the one of the submitted run.

## Data

The datasets supplied by the instructor, unchanged, in `data/`:

| File | SHA-256 |
|---|---|
| `data/linear.npz` | `ae349a9f17e415c8690826280f2d28ff801806be87ff70e145cdf701e64f1970` |
| `data/xor.npz` | `66140aa8f6081e7968d42249b75a9350d16929ed7e548db08739b0de399ac17f` |
| `data/circles.npz` | `8f2a6a0ccd11eae50015dac7122225267aa7a6d6e72830f277f03ac3ffb22f64` |

Each archive holds `X_train`, `y_train`, `X_val`, `y_val`, `X_test`, `y_test` with 6000,
2000 and 1000 examples, two `float64` features per example and labels in {0, 1}.
`data/manifest.json` records the same hashes, the shapes, the dtypes and the seeds the
instructor used to generate the data (1101, 1102, 1103); `data/DATASET.md` describes the
format. The code checks shapes, finite values and labels of every split before training.
The test split is loaded and checked with the others, but no model is evaluated on it until
every model choice has been frozen.

## Random seeds and determinism

| Where | Seed |
|---|---|
| Network initialization | seeds 0, 1, 2 for every (h, λ): each run starts from a new `np.random.default_rng(seed)`, draws `W1` first, then `W2`; biases start at zero |
| Implementation checks | `np.random.default_rng(12345)` (`CHECK_SEED` in `main.py`), only for the random parameters used in the checks |
| Logistic regression | no randomness: every parameter starts at zero |
| Linear SVM | no randomness: `SVC(kernel="linear")` is deterministic |
| Data | generated by the instructor with seeds 1101, 1102, 1103 (not regenerated here) |

Training uses full-batch gradient descent with a fixed sample order, so nothing is sampled
during training. Two runs on the same machine give identical numbers; only the timing
columns change. On a different CPU or numerical library the last decimal digits may differ
(see [Checking a run against the submitted results](#checking-a-run-against-the-submitted-results)). All fixed
choices (grids, learning rates, training budget, seeds) are collected in `src/config.py`.

## What `python main.py` does

1. **Implementation checks.** The format of every split and the standardization of the
   training features are checked. For both hand-written models, the vectorized predictions
   and cross-entropy are compared with a separate per-example computation, every gradient
   shape is checked, and the gradients are compared with central finite differences of the
   regularized objective. The fitted SVM is checked against wᵀu + b computed by hand. A
   failed check stops the run with an error, before any result file is written.
2. **Training and model selection.** For each dataset, every candidate is trained with
   exactly 1000 full-batch gradient updates on the standardized training split
   (standardization fitted on the training split only), and the last iterate is kept, with
   no early stopping. Losses and errors are recorded at initialization and every 10 updates.

   | Model | Candidates | Learning rate | Selection on validation (ties) |
   |---|---|---|---|
   | Logistic regression, on the original inputs and, for `xor` and `circles`, on the mapped features ϕ(x) | λ ∈ {0, 10⁻³, 10⁻²} | 0.1 | smallest final validation error (larger λ) |
   | ReLU network, seeds 0, 1, 2 | h ∈ {2, 16}, λ ∈ {0, 10⁻³} | 0.05 | smallest mean final validation error over the seeds (smaller h, then larger λ) |
   | Linear SVM | C ∈ {0.1, 1, 10} | library solver | smallest validation error (smaller C) |

   The feature maps are ϕ(x) = (x₁, x₂, x₁x₂)ᵀ for `xor` and ϕ(x) = (x₁, x₂, x₁² + x₂²)ᵀ for
   `circles`, applied to the raw coordinates before standardization.
3. **Test evaluation.** The selected models are frozen and evaluated once on the test split,
   without refitting. The run writes the results table and the report figures, including the
   training curves on `xor`.
4. A summary of all candidates and of the final table is printed in the terminal.

## Outputs

Every run writes these files to `current_results/`, in machine-readable form. The same files
from the submitted run, the ones used in the report, are in `results_reference/`.

| File | Content |
|---|---|
| `final_table.csv`, `final_table.md` | the results table of the report: selected hyperparameters, training/validation/test classification **errors**, test cross-entropy, training time |
| `selection.json` | the hyperparameters selected on validation for every dataset and model |
| `logistic_candidates.csv` | final metrics of every logistic regression candidate (one row per feature set and λ) |
| `network_configs.csv` | mean and sample standard deviation over the seeds of every (h, λ), used for the selection |
| `network_runs.csv` | final metrics of every network run (one row per h, λ, seed), with the number of dead ReLU units |
| `svm_candidates.csv` | final metrics of every SVM (one row per C), with ‖w‖ and the number of support vectors |
| `logistic_history.csv`, `network_history.csv` | training objective, cross-entropy and errors every 10 updates of every run (the data behind the training curves) |
| `logistic_models.json`, `network_models.json`, `svm_models.json` | standardizer and final parameters of every trained model |
| `test_evaluation.csv` | evaluation of the selected models on every split, test included, one row per trained model (each network seed separately) |
| `checks.json` | measured results of the implementation checks |
| `environment.json` | versions, machine, seeds and run time of the run |
| `figures/decision_regions.pdf` / `.png` | decision regions and boundaries of the selected models, on the training points |
| `figures/training_curves_xor.pdf` / `.png` | training curves of the selected models on `xor` |
| `figures/network_h2_seeds.pdf` / `.png` | decision regions of the three seeds of the network with h = 2, λ = 0 on `xor` and `circles`, with their validation errors |

Values in the tables are classification errors, not accuracies. For the network they are the
mean and sample standard deviation (ddof = 1) over seeds 0, 1, 2 of the selected
configuration.

## Project structure

```
main.py                  runs everything (python main.py)
src/
  config.py              fixed choices (none tuned): grids, learning rates, budget, seeds
  data.py                loading, format checks, standardization, feature maps
  metrics.py             sigmoid, cross-entropy, classification error
  logistic_regression.py logistic regression (NumPy only)
  neural_network.py      one-hidden-layer ReLU network (NumPy only)
  svm_model.py           linear SVM baseline (scikit-learn)
  training.py            training loop, diagnostics, selection rules
  checks.py              implementation checks
  evaluation.py          test evaluation of the selected models and the results table
  plots.py               report figures
  console.py             progress bar and terminal summary (presentation only)
tools/compare_results.py compares a new run with the submitted results
data/                    the supplied datasets
results_reference/       the results of the submitted run (used in the report)
current_results/         everything a run writes (created by python main.py)
requirements.txt         packages needed (minimum versions)
requirements-lock.txt    exact versions used for the submitted results
report/report.pdf        the report
LICENSE                  MIT license (code and report; not the datasets)
```

## Checking a run against the submitted results

To confirm that a run, on this or another computer, reproduces the submitted numbers:

```bash
python main.py                           # writes a new run to current_results/
python tools/compare_results.py check    # compares current_results/ with results_reference/
```

Timing columns and `environment.json` are ignored, and numbers are compared with a tolerance
of 10⁻⁶. The command prints `OK, results reproduced` and exits with code 0 when everything
matches. The figures are not compared automatically: the new ones are in
`current_results/figures/`, the submitted ones in `results_reference/figures/`.

`main.py` never writes to `results_reference/`, so the submitted numbers stay available
however many times it is run. Only `python tools/compare_results.py save` replaces them
with a copy of `current_results/`: use it only to make a new run the reference on purpose.

## Optional: interactive dashboard

The `dashboard/` folder contains an exploration aid that is not part of the graded
deliverables. When the folder is present, `python main.py` also writes
`dashboard/dashboard.html`, a self-contained page to open in a browser (no internet
connection needed): it replays, step by step, the decision boundary of every
gradient-descent run together with its training and validation curves, and compares the
SVM candidates. It uses training and validation data only. Its charts are drawn by the page
itself in the browser; the figures of the report are made with matplotlib (`src/plots.py`).
If `dashboard/dashboard.html` is already there, open it directly; otherwise `python main.py`
builds it. Without the `dashboard/` folder, this step is skipped.

## License

The code and the report are released under the MIT License (see [`LICENSE`](LICENSE)). The
datasets in `data/` were supplied by the instructor for the course and are not covered by
this license.
