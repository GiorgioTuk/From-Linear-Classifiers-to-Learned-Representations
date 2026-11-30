"""Training loop shared by the hand-written models, diagnostics, and model selection."""
import time

import numpy as np

from .config import LOG_EVERY, N_STEPS
from .metrics import classification_error


def diagnostics(model, U_train, y_train, U_val, y_val, step):
    """Everything the assignment asks to record during training (never the test split)."""
    return {
        "step": step,
        "train_objective": model.objective(U_train, y_train),       # regularized, what GD minimizes
        "train_ce": model.cross_entropy(U_train, y_train),          # unregularized
        "train_error": classification_error(model.predict(U_train), y_train),
        "val_ce": model.cross_entropy(U_val, y_val),                # unregularized
        "val_error": classification_error(model.predict(U_val), y_val),
    }


def train(model, U_train, y_train, U_val, y_val, n_steps=N_STEPS, log_every=LOG_EVERY, on_log=None):
    """Exactly n_steps full-batch gradient updates on the training split.

    Diagnostics are recorded at step 0 (initialization) and every `log_every` updates,
    including the last iterate, which is the model we keep (no early stopping).
    The validation split is only observed for the curves: it never affects an update.
    If the objective, a gradient or a diagnostic becomes non-finite, the run stops,
    keeps its last valid diagnostics and is marked as failed.
    `on_log(step, model)`, if given, is called at every recorded step (used to keep
    parameter snapshots for the dashboard); its time counts as diagnostics time.
    """
    history, status, steps_done, diag_time = [], "ok", 0, 0.0
    start = time.perf_counter()
    # iteration t first records the diagnostics of the CURRENT parameters (after t updates),
    # then makes update t + 1; the last iteration only records, so exactly n_steps updates are made
    for t in range(n_steps + 1):
        if t % log_every == 0 or t == n_steps:
            t0 = time.perf_counter()
            record = diagnostics(model, U_train, y_train, U_val, y_val, t)
            finite = all(np.isfinite(v) for v in record.values())
            if finite:
                history.append(record)
                if on_log is not None:
                    on_log(t, model)
            diag_time += time.perf_counter() - t0
            if not finite:
                status = f"failed: non-finite diagnostics at step {t}"
                break
        if t == n_steps:
            break
        if not model.step(U_train, y_train):
            status = f"failed: non-finite objective or gradient at update {t + 1}"
            break
        steps_done += 1
    total = time.perf_counter() - start
    return {
        "status": status,
        "steps_done": steps_done,
        "history": history,
        "final": history[-1],
        "time_total_s": total,                       # includes the diagnostic evaluations
        "time_diagnostics_s": diag_time,
        "time_updates_only_s": total - diag_time,    # gradient updates without diagnostics
    }


def select_logistic(candidates):
    """Smallest final validation error among finished runs; a tie goes to the larger lambda."""
    eligible = [c for c in candidates if c["status"] == "ok"]
    if not eligible:
        return None
    return min(eligible, key=lambda c: (c["val_error"], -c["lam"]))


def select_network(configs):
    """Smallest mean final validation error over the seeds, among configurations whose
    runs ALL finished; ties go to the smaller h, then to the larger lambda.

    The mean is compared through the integer total of validation mistakes over the
    seeds (same order as the mean, but ties are detected exactly, without rounding).
    """
    eligible = [c for c in configs if c["all_runs_finished"]]
    if not eligible:
        return None
    return min(eligible, key=lambda c: (c["val_errors_count_total"], c["h"], -c["lam"]))
