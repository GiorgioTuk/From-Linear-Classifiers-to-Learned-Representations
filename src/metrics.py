"""Sigmoid, cross-entropy and classification error shared by the hand-written models."""
import numpy as np


def sigmoid(z):
    """1 / (1 + e^{-z}) written as exp(-log(1 + e^{-z})): no overflow for large |z|."""
    return np.exp(-np.logaddexp(0.0, -np.asarray(z, dtype=float)))


def bce_from_logits(z, y):
    """Mean binary cross-entropy (natural log) of p = sigmoid(z).

    -[y log p + (1 - y) log(1 - p)] simplifies to log(1 + e^z) - y z, which never takes
    the log of 0, even when p rounds to exactly 0 or 1 in floating point.
    """
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


def predict_from_proba(p):
    """The homework's decision rule: y_hat = 1{p >= 1/2}."""
    return (p >= 0.5).astype(np.int64)


def classification_error(y_pred, y):
    """E_S = (1/m) * #{i : y_hat_i != y_i}."""
    return float(np.mean(y_pred != y))
