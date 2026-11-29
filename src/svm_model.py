"""Linear soft-margin SVM baseline: sklearn.svm.SVC(kernel="linear"), as allowed by the assignment.

SVC minimizes  (1/2) ||w||^2 + C * sum_i hinge(y~_i (w . u_i + b))   with y~ = 2y - 1,
i.e. C multiplies a SUM over the 6000 training examples: a large C means LITTLE
regularization. libsvm solves the dual problem (it is not gradient descent and has
no 1000-step budget), so its fitting time is not comparable with our GD loops.
The SVM gives scores, not probabilities: only classification error is reported.
"""
import time

import numpy as np
from sklearn.svm import SVC

from .metrics import classification_error


def fit_svm(U_train, y_train, C):
    """Fit SVC(kernel="linear", C=C) with the library defaults otherwise; deterministic."""
    model = SVC(kernel="linear", C=C)
    start = time.perf_counter()
    model.fit(U_train, y_train)
    return model, time.perf_counter() - start


def describe_svm(model, U, y, name, C, fit_time):
    """Final metrics and a few facts that help reading the result."""
    w = model.coef_[0]
    pred_train = model.predict(U["train"])
    return {
        "dataset": name, "C": C,
        "train_error": classification_error(pred_train, y["train"]),
        "val_error": classification_error(model.predict(U["val"]), y["val"]),
        "val_errors_count": int(np.sum(model.predict(U["val"]) != y["val"])),
        "w_norm": float(np.linalg.norm(w)),
        "intercept": float(model.intercept_[0]),
        "n_support_vectors": int(model.n_support_.sum()),
        "constant_on_train": bool(np.unique(pred_train).size == 1),
        "fit_time_s": fit_time,
    }


def select_svm(candidates):
    """Smallest final validation error; a tie goes to the smaller C."""
    return min(candidates, key=lambda c: (c["val_errors_count"], c["C"]))
