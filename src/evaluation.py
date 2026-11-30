"""Experiment C: evaluation of the FROZEN selected models on every split, test included.

Called only after every choice (lambda, (h, lambda), C) has been made on validation.
No model is refitted: the models trained on the original training split are evaluated
as they are, so the test numbers are directly comparable with the training curves.
"""
import numpy as np

from .config import SPLITS
from .metrics import classification_error


def evaluate_probabilistic(model, U, y):
    """Classification error and unregularized mean BCE on train, val and test."""
    out = {}
    for s in SPLITS:
        pred = model.predict(U[s])
        out[f"{s}_error"] = classification_error(pred, y[s])
        out[f"{s}_errors_count"] = int(np.sum(pred != y[s]))
        out[f"{s}_ce"] = model.cross_entropy(U[s], y[s])
    return out


def evaluate_svm(model, U, y):
    """Classification error only (SVC.predict); the SVM has no probabilities, so no CE."""
    out = {}
    for s in SPLITS:
        pred = model.predict(U[s])
        out[f"{s}_error"] = classification_error(pred, y[s])
        out[f"{s}_errors_count"] = int(np.sum(pred != y[s]))
        out[f"{s}_ce"] = None
    return out


def _mean_std(values):
    """Mean and sample standard deviation (ddof=1); the std is None for a single value."""
    values = np.asarray(values, dtype=float)
    return float(values.mean()), (float(values.std(ddof=1)) if values.size > 1 else None)


def evaluate_frozen(frozen):
    """frozen: {dataset: [entry, ...]}, one entry per selected model family, with keys
    family, label, hyper, models (one per seed, or one), seeds, U, y, times, times_updates.

    Returns (detail_rows, table_rows): one detail row per trained model, one table row
    per dataset and family (mean and sample std, ddof=1, over the seeds for the network).
    """
    detail, table = [], []
    for name, entries in frozen.items():
        for e in entries:
            evaluate = evaluate_svm if e["family"] == "svm" else evaluate_probabilistic
            per_model = [evaluate(m, e["U"], e["y"]) for m in e["models"]]
            for seed, metrics in zip(e["seeds"], per_model):
                detail.append({"dataset": name, "model": e["family"], "hyperparameters": e["hyper"],
                               "seed": "" if seed is None else seed, **metrics})
            row = {"dataset": name, "model": e["label"], "hyperparameters": e["hyper"], "runs": len(per_model)}
            for s in SPLITS:
                row[f"{s}_error"], row[f"{s}_error_std"] = _mean_std([m[f"{s}_error"] for m in per_model])
            if e["family"] == "svm":
                row["test_ce"], row["test_ce_std"] = None, None
            else:
                row["test_ce"], row["test_ce_std"] = _mean_std([m["test_ce"] for m in per_model])
            row["train_time_s"] = float(np.mean(e["times"]))
            row["train_time_updates_only_s"] = (float(np.mean(e["times_updates"]))
                                                if e["times_updates"] is not None else None)
            row["time_note"] = e["time_note"]
            table.append(row)
    return detail, table


def markdown_table(table):
    """The Section 6 results table as Markdown (values are classification ERRORS, in %)."""
    def err(row, s):
        """Error on split `s` in %, with ± std when the row averages several seeds."""
        v, sd = row[f"{s}_error"], row[f"{s}_error_std"]
        return f"{100 * v:.2f}" + (f" ± {100 * sd:.2f}" if sd is not None else "")

    def ce(row):
        """Test cross-entropy (empty for the SVM), with ± std for the network."""
        if row["test_ce"] is None:
            return ""
        return f"{row['test_ce']:.4f}" + (f" ± {row['test_ce_std']:.4f}" if row["test_ce_std"] is not None else "")

    lines = ["| Dataset | Model | Selected | Train err. (%) | Val. err. (%) | Test err. (%) | Test CE | Train time (s) |",
             "|---|---|---|---:|---:|---:|---:|---:|"]
    for r in table:
        lines.append(f"| {r['dataset']} | {r['model']} | {r['hyperparameters']} | {err(r, 'train')} | "
                     f"{err(r, 'val')} | {err(r, 'test')} | {ce(r)} | {r['train_time_s']:.2f} |")
    lines.append("")
    lines.append("Values are classification errors (not accuracies). Network: mean ± sample standard deviation "
                 "(ddof=1) over seeds 0, 1, 2 of the selected configuration. Test CE is the unregularized mean "
                 "binary cross-entropy; the SVM gives scores, not probabilities, so it has none. Training time: "
                 "hand-written models include the diagnostic evaluations (every 10 updates); the SVM time is "
                 "libsvm's fit and is not comparable with the gradient-descent loops.")
    return "\n".join(lines)
