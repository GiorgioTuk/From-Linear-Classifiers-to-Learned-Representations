"""Every fixed choice of the assignment, in one place (Section 5 of the homework).

Nothing here is tuned: the grids, learning rates, seeds and budget are the ones the
assignment prescribes, so that every model is compared under the same protocol.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent   # project folder (the one containing main.py)
DATA_DIR = ROOT / "data"                        # the supplied .npz archives
RESULTS_DIR = ROOT / "current_results"          # everything main.py writes (rewritten at every run)
REFERENCE_DIR = ROOT / "results_reference"      # the submitted results: main.py never writes here

DATASETS = ("linear", "xor", "circles")
SPLITS = ("train", "val", "test")
SPLIT_SIZES = {"train": 6000, "val": 2000, "test": 1000}

# Training budget shared by the hand-written models: exactly this many full-batch
# gradient updates, then the last iterate is evaluated (no early stopping).
N_STEPS = 1000
LOG_EVERY = 10          # diagnostics at step 0 (initialization) and every 10 updates

# Logistic regression: penalty strengths tried, and the gradient-descent learning rate.
LOGISTIC_LAMBDAS = (0.0, 1e-3, 1e-2)
LOGISTIC_LR = 0.1

# ReLU network: hidden widths and penalty strengths tried, learning rate, and the seeds
# of the independent initializations of every (h, lambda).
NETWORK_HIDDEN = (2, 16)
NETWORK_LAMBDAS = (0.0, 1e-3)
NETWORK_LR = 0.05
NETWORK_SEEDS = (0, 1, 2)

# Linear SVM: values of C tried (C multiplies the SUM of the hinge losses).
SVM_C = (0.1, 1.0, 10.0)

# Experiment C: noisy dataset whose training curves are plotted. Chosen on 2026-11-29,
# BEFORE any test result was computed, looking only at training/validation curves.
CURVES_DATASET = "xor"

# Report figure of the small network: decision regions of every seed of this (h, lambda) on
# these datasets, drawn on the training points (no test data). It is the configuration whose
# seeds disagree on xor, used in the report to separate optimization failures from limits of
# the model class.
SEED_FIGURE_CONFIG = (2, 0.0)
SEED_FIGURE_DATASETS = ("xor", "circles")

# Smallest achievable classification error (Bayes error) of each data-generating process,
# derived from the generator described in data/manifest.json, not from the samples
# (rho = probability that the generator flips a label, Phi = standard normal CDF):
#   xor:     quadrant rule 1{x1 x2 < 0}; rho + (1 - 2 rho) * 2 p (1 - p), p = Phi(-0.8 / 0.25), rho = 0.1
#   circles: radius threshold r* = 0.951 (numerical integration); clean error ~3e-5, rho = 0.05
#   linear:  noise-free and separated by a margin.
# Used only as a reference line in the console summary and in the plots.
BAYES_ERROR = {"linear": 0.0, "xor": 0.1011, "circles": 0.0500}
