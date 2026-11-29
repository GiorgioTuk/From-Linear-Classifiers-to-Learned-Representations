"""Logistic regression trained by full-batch gradient descent, written with NumPy only.

Model:      p(u) = sigmoid(w . u + b)
Objective:  J(w, b) = (1/n) sum_i BCE(y_i, p_i) + lam * ||w||^2
            (natural log, no 1/2 in front of the penalty, bias b NOT penalized)
Gradients:  with r_i = (p_i - y_i) / n,
            dJ/dw = U^T r + 2 lam w,     dJ/db = sum_i r_i
"""
import numpy as np

from .metrics import bce_from_logits, predict_from_proba, sigmoid


class LogisticRegression:
    def __init__(self, n_features, lam, lr):
        self.lam = float(lam)
        self.lr = float(lr)
        self.w = np.zeros(n_features)   # the assignment initializes every parameter at zero
        self.b = 0.0

    # ----------------------------------------------------------------- prediction
    def logits(self, U):
        return U @ self.w + self.b

    def predict_proba(self, U):
        return sigmoid(self.logits(U))

    def predict(self, U):
        return predict_from_proba(self.predict_proba(U))

    # ------------------------------------------------------------ loss / objective
    def cross_entropy(self, U, y):
        """Unregularized mean BCE: the quantity reported on every split."""
        return bce_from_logits(self.logits(U), y)

    def penalty(self):
        return self.lam * float(self.w @ self.w)

    def objective(self, U, y):
        """Regularized training objective J = BCE + lam * ||w||^2 (the one we minimize)."""
        return self.cross_entropy(U, y) + self.penalty()

    # ------------------------------------------------------------------ gradients
    def gradients(self, U, y):
        """Return (J, dJ/dw, dJ/db) at the current parameters, from one pass over U."""
        z = self.logits(U)
        r = (sigmoid(z) - y) / len(y)             # dJ/dz_i for the mean BCE
        grad_w = U.T @ r + 2.0 * self.lam * self.w
        grad_b = float(r.sum())
        J = bce_from_logits(z, y) + self.penalty()
        return J, grad_w, grad_b

    def step(self, U, y):
        """One full-batch gradient update. Returns False (and does not move) if the
        objective or a gradient is not finite, so the caller can stop the run."""
        J, grad_w, grad_b = self.gradients(U, y)
        if not (np.isfinite(J) and np.isfinite(grad_w).all() and np.isfinite(grad_b)):
            return False
        self.w = self.w - self.lr * grad_w
        self.b = self.b - self.lr * grad_b
        return True

    # ------------------------------------------------------------------- export
    def parameters(self):
        return {"w": self.w.tolist(), "b": self.b}
