"""One-hidden-layer ReLU network with a sigmoid output, trained by full-batch gradient descent.

Shapes (n examples, d inputs, h hidden units), one example per row:
    U (n, d)    W1 (h, d)    b1 (h,)    W2 (1, h)    b2 scalar

Forward:    Z1 = U W1^T + b1        A = ReLU(Z1)        z2 = A W2^T + b2        p = sigmoid(z2)
Objective:  F = (1/n) sum_i BCE(y_i, p_i) + lam * (||W1||^2 + ||W2||^2)
            (natural log, no 1/2 in front of the penalty, biases NOT penalized)
Backward:   with r = (p - y) / n                                  (n,)
            dF/dW2 = r^T A + 2 lam W2        dF/db2 = sum_i r_i
            D1     = (r W2) * 1{Z1 > 0}      (n, h)   ReLU'(0) = 0, hence the strict ">"
            dF/dW1 = D1^T U + 2 lam W1       dF/db1 = column sums of D1
"""
import numpy as np

from .metrics import bce_from_logits, predict_from_proba, sigmoid


class NeuralNetwork:
    """Binary classifier u -> sigmoid(W2 ReLU(W1 u + b1) + b2) on standardized features.

    hidden: number h of hidden ReLU units;  lam: penalty strength on the weights;
    lr: gradient-descent learning rate;  seed: seed of this run's initialization.
    """

    def __init__(self, n_features, hidden, lam, lr, seed):
        """Fresh initialization for every (h, lam, seed), as the assignment requires:
        a new generator from the seed, W1 drawn first with VARIANCE 2/d, then W2 with
        VARIANCE 1/h (numpy wants the standard deviation, hence the square roots),
        all biases at zero."""
        self.hidden, self.lam, self.lr, self.seed = int(hidden), float(lam), float(lr), int(seed)
        rng = np.random.default_rng(seed)
        d, h = n_features, hidden
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / d), size=(h, d))
        self.W2 = rng.normal(0.0, np.sqrt(1.0 / h), size=(1, h))
        self.b1 = np.zeros(h)
        self.b2 = 0.0

    # ----------------------------------------------------------------- prediction
    def forward(self, U):
        """Forward pass; returns the intermediate values that backpropagation needs."""
        Z1 = U @ self.W1.T + self.b1          # (n, h) pre-activations
        A = np.maximum(Z1, 0.0)               # (n, h) ReLU
        z2 = A @ self.W2[0] + self.b2         # (n,)  output logits
        return Z1, A, z2

    def logits(self, U):
        """Output scores z2_i, shape (n,)."""
        return self.forward(U)[2]

    def predict_proba(self, U):
        """Estimated P(y = 1 | u_i) = sigmoid(z2_i), shape (n,)."""
        return sigmoid(self.logits(U))

    def predict(self, U):
        """Predicted labels in {0, 1}: 1 where the probability is at least 1/2."""
        return predict_from_proba(self.predict_proba(U))

    # ------------------------------------------------------------ loss / objective
    def cross_entropy(self, U, y):
        """Unregularized mean BCE: the quantity reported on every split."""
        return bce_from_logits(self.logits(U), y)

    def penalty(self):
        """lam * (||W1||^2 + ||W2||^2), squared Frobenius norms (the biases are not penalized)."""
        return self.lam * (float(np.sum(self.W1 ** 2)) + float(np.sum(self.W2 ** 2)))

    def objective(self, U, y):
        """Regularized training objective F (the one gradient descent minimizes)."""
        return self.cross_entropy(U, y) + self.penalty()

    # ------------------------------------------------------------------ gradients
    def gradients(self, U, y):
        """Return (F, grads) at the current parameters; grads has keys W1, b1, W2, b2
        with the same shapes as the parameters (b2 is a scalar)."""
        Z1, A, z2 = self.forward(U)
        # output layer: same residual as logistic regression, with A in place of the inputs
        r = (sigmoid(z2) - y) / len(y)                       # dF/dz2_i
        grad_W2 = (r @ A)[None, :] + 2.0 * self.lam * self.W2
        grad_b2 = float(r.sum())
        # hidden layer: send r back through W2, then through the ReLU (zero where inactive)
        D1 = np.outer(r, self.W2[0]) * (Z1 > 0)              # dF/dZ1, with ReLU'(0) = 0
        grad_W1 = D1.T @ U + 2.0 * self.lam * self.W1
        grad_b1 = D1.sum(axis=0)
        F = bce_from_logits(z2, y) + self.penalty()
        return F, {"W1": grad_W1, "b1": grad_b1, "W2": grad_W2, "b2": grad_b2}

    def step(self, U, y):
        """One full-batch gradient update. Returns False (and does not move) if the
        objective or any gradient is not finite, so the caller can stop the run."""
        F, g = self.gradients(U, y)
        if not (np.isfinite(F) and all(np.isfinite(v).all() for v in g.values())):
            return False
        self.W1 = self.W1 - self.lr * g["W1"]
        self.b1 = self.b1 - self.lr * g["b1"]
        self.W2 = self.W2 - self.lr * g["W2"]
        self.b2 = self.b2 - self.lr * g["b2"]
        return True

    # ------------------------------------------------------------------ diagnostics
    def dead_units(self, U):
        """Hidden units that are inactive (Z1 <= 0) on every row of U: they output 0
        everywhere, get zero data gradient, and contribute nothing to the boundary."""
        return int(np.sum(~(self.forward(U)[0] > 0).any(axis=0)))

    def parameters(self):
        """Current parameters as plain Python values (for the JSON results files)."""
        return {"W1": self.W1.tolist(), "b1": self.b1.tolist(), "W2": self.W2.tolist(), "b2": self.b2}
