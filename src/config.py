"""Every fixed choice of the assignment, in one place (Section 5 of the homework)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

DATASETS = ("linear", "xor", "circles")
SPLITS = ("train", "val", "test")
SPLIT_SIZES = {"train": 6000, "val": 2000, "test": 1000}

# Training budget shared by the hand-written models: exactly this many full-batch
# gradient updates, then the last iterate is evaluated (no early stopping).
N_STEPS = 1000
LOG_EVERY = 10          # diagnostics at step 0 (initialization) and every 10 updates

LOGISTIC_LAMBDAS = (0.0, 1e-3, 1e-2)
LOGISTIC_LR = 0.1

NETWORK_HIDDEN = (2, 16)
NETWORK_LAMBDAS = (0.0, 1e-3)
NETWORK_LR = 0.05
NETWORK_SEEDS = (0, 1, 2)

SVM_C = (0.1, 1.0, 10.0)

# Experiment C: noisy dataset whose training curves are plotted. Chosen on 2026-11-29,
# BEFORE any test result was computed, looking only at training/validation curves.
CURVES_DATASET = "xor"

# Smallest achievable classification error (Bayes error) of each data-generating process,
# derived from the generator described in data/manifest.json, not from the samples:
#   xor:     quadrant rule 1{x1 x2 < 0}; rho + (1 - 2 rho) * 2 p (1 - p), p = Phi(-0.8 / 0.25), rho = 0.1
#   circles: radius threshold r* = 0.951 (numerical integration); clean error ~3e-5, rho = 0.05
#   linear:  noise-free and separated by a margin.
# Used only as a reference line in the console summary and in the plots.
BAYES_ERROR = {"linear": 0.0, "xor": 0.1011, "circles": 0.0500}
