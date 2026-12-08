"""Implementation checks (Section 4 of the assignment), run before any experiment.

For each hand-written model: (a) the vectorized predictions and cross-entropy agree
with a separate, deliberately slow per-example computation; (b) every gradient has
the shape of its parameter; (c) the analytic gradient agrees with central finite
differences of the full regularized objective. For the SVM: the fitted SVC agrees
with w . u + b computed by hand. Each check raises AssertionError if it fails, so
main.py stops before writing any result; otherwise it returns its measured gaps, which
end up in current_results/checks.json.

Finite-difference agreement is measured by the relative error
|analytic - numeric| / (|analytic| + |numeric|), which is meaningful for both large
and tiny gradient components (the 1e-12 floor avoids dividing by zero).
"""
import math

import numpy as np

from .logistic_regression import LogisticRegression
from .neural_network import NeuralNetwork


def check_standardized(U_train, tol=1e-9):
    """Training features after standardization: mean ~ 0 and std (ddof=0) ~ 1."""
    mean_dev = float(np.max(np.abs(U_train.mean(axis=0))))
    std_dev = float(np.max(np.abs(U_train.std(axis=0, ddof=0) - 1.0)))
    assert mean_dev < tol and std_dev < tol, (mean_dev, std_dev)
    return {"max_abs_mean": mean_dev, "max_abs_std_minus_1": std_dev}


def _logistic_one_example(w, b, u):
    """Separate, deliberately non-vectorized evaluation of p = sigmoid(w . u + b)."""
    z = b
    for j in range(len(w)):
        z += w[j] * u[j]
    return 1.0 / (1.0 + math.exp(-z))


def check_logistic(U_train, y_train, rng, n_examples=5, eps=1e-6):
    """(a) vectorized vs per-example predictions and cross-entropy,
    (b) gradient shapes, (c) gradients against central finite differences.

    Uses random non-zero parameters and lam > 0: at the zero initialization every
    prediction is 1/2 and the penalty gradient vanishes, so mistakes could hide.
    """
    d = U_train.shape[1]
    model = LogisticRegression(n_features=d, lam=1e-2, lr=0.1)
    model.w = rng.normal(size=d)
    model.b = float(rng.normal())

    # (a) predictions and per-example cross-entropy
    U5, y5 = U_train[:n_examples], y_train[:n_examples]
    p_vec = model.predict_proba(U5)
    p_one = np.array([_logistic_one_example(model.w, model.b, u) for u in U5])
    ce_one = np.mean([-(yi * math.log(pi) + (1 - yi) * math.log(1 - pi)) for pi, yi in zip(p_one, y5)])
    pred_diff = float(np.max(np.abs(p_vec - p_one)))
    ce_diff = abs(model.cross_entropy(U5, y5) - ce_one)
    labels_equal = bool(np.array_equal(model.predict(U5), (p_one >= 0.5).astype(int)))

    # (b) shapes
    F, grad_w, grad_b = model.gradients(U_train, y_train)
    shapes = {"w": list(model.w.shape), "grad_w": list(grad_w.shape),
              "b": "scalar", "grad_b": "scalar" if np.ndim(grad_b) == 0 else list(np.shape(grad_b))}
    assert grad_w.shape == model.w.shape and np.ndim(grad_b) == 0

    # (c) finite differences on the full regularized objective:
    #     dF/dtheta ~ (F(theta + eps) - F(theta - eps)) / (2 eps), one parameter at a time
    numeric_w = np.zeros(d)
    for j in range(d):
        w0 = model.w.copy()
        model.w = w0.copy(); model.w[j] += eps
        F_plus = model.objective(U_train, y_train)
        model.w = w0.copy(); model.w[j] -= eps
        F_minus = model.objective(U_train, y_train)
        model.w = w0
        numeric_w[j] = (F_plus - F_minus) / (2 * eps)
    b0 = model.b
    model.b = b0 + eps; F_plus = model.objective(U_train, y_train)
    model.b = b0 - eps; F_minus = model.objective(U_train, y_train)
    model.b = b0
    numeric_b = (F_plus - F_minus) / (2 * eps)
    analytic = np.append(grad_w, grad_b)
    numeric = np.append(numeric_w, numeric_b)
    rel_err = float(np.max(np.abs(analytic - numeric) / np.maximum(1e-12, np.abs(analytic) + np.abs(numeric))))

    assert pred_diff < 1e-12 and ce_diff < 1e-12 and labels_equal, (pred_diff, ce_diff)
    assert rel_err < 1e-6, rel_err
    return {"max_abs_diff_proba": pred_diff, "abs_diff_cross_entropy": ce_diff,
            "same_predicted_labels": labels_equal, "shapes": shapes,
            "finite_difference_max_rel_error": rel_err}


def _network_one_example(W1, b1, W2, b2, u):
    """Separate, deliberately non-vectorized forward pass for one input u."""
    z2 = b2
    for k in range(W1.shape[0]):
        z = b1[k]
        for j in range(len(u)):
            z += W1[k, j] * u[j]
        z2 += W2[0, k] * (z if z > 0 else 0.0)
    return 1.0 / (1.0 + math.exp(-z2))


def check_network(U_train, y_train, hidden, rng, n_examples=5, n_fd=500, eps=1e-6):
    """Same three checks as for logistic regression, for the ReLU network.

    Starts from the assignment's initialization (seed drawn from `rng`) and then gives
    the biases random values, so that every parameter is exercised; lam > 0 so that
    the penalty gradient is checked as well. The finite-difference check uses the
    first `n_fd` training examples (a kink of ReLU is almost never crossed there).
    """
    d = U_train.shape[1]
    model = NeuralNetwork(n_features=d, hidden=hidden, lam=1e-2, lr=0.05, seed=int(rng.integers(1_000_000)))
    model.b1 = rng.normal(0.0, 0.5, size=hidden)
    model.b2 = float(rng.normal(0.0, 0.5))

    # (a) predictions and per-example cross-entropy
    U5, y5 = U_train[:n_examples], y_train[:n_examples]
    p_vec = model.predict_proba(U5)
    p_one = np.array([_network_one_example(model.W1, model.b1, model.W2, model.b2, u) for u in U5])
    ce_one = np.mean([-(yi * math.log(pi) + (1 - yi) * math.log(1 - pi)) for pi, yi in zip(p_one, y5)])
    pred_diff = float(np.max(np.abs(p_vec - p_one)))
    ce_diff = abs(model.cross_entropy(U5, y5) - ce_one)
    labels_equal = bool(np.array_equal(model.predict(U5), (p_one >= 0.5).astype(int)))

    # (b) shapes of every weight and bias gradient
    _, grads = model.gradients(U_train, y_train)
    shapes = {}
    for name in ("W1", "b1", "W2", "b2"):
        param_shape, grad_shape = np.shape(getattr(model, name)), np.shape(grads[name])
        assert param_shape == grad_shape, (name, param_shape, grad_shape)
        shapes[name] = {"param": list(param_shape) or "scalar", "grad": list(grad_shape) or "scalar"}
    assert shapes["W1"]["param"] == [hidden, d] and shapes["W2"]["param"] == [1, hidden]

    # (c) finite differences on the regularized objective, every single parameter
    Uf, yf = U_train[:n_fd], y_train[:n_fd]
    _, grads = model.gradients(Uf, yf)
    analytic, numeric = [], []
    for name in ("W1", "b1", "W2"):
        arr = getattr(model, name)   # the model's own array: changing arr.flat[k] moves the model
        for k in range(arr.size):
            old = arr.flat[k]
            arr.flat[k] = old + eps; F_plus = model.objective(Uf, yf)
            arr.flat[k] = old - eps; F_minus = model.objective(Uf, yf)
            arr.flat[k] = old
            analytic.append(grads[name].flat[k])
            numeric.append((F_plus - F_minus) / (2 * eps))
    old = model.b2                # b2 is a Python float, so it is perturbed separately
    model.b2 = old + eps; F_plus = model.objective(Uf, yf)
    model.b2 = old - eps; F_minus = model.objective(Uf, yf)
    model.b2 = old
    analytic.append(grads["b2"]); numeric.append((F_plus - F_minus) / (2 * eps))
    analytic, numeric = np.array(analytic), np.array(numeric)
    rel_err = float(np.max(np.abs(analytic - numeric) / np.maximum(1e-12, np.abs(analytic) + np.abs(numeric))))

    assert pred_diff < 1e-12 and ce_diff < 1e-12 and labels_equal, (pred_diff, ce_diff)
    assert rel_err < 1e-5, rel_err
    return {"hidden": hidden, "n_parameters": int(analytic.size),
            "max_abs_diff_proba": pred_diff, "abs_diff_cross_entropy": ce_diff,
            "same_predicted_labels": labels_equal, "shapes": shapes,
            "finite_difference_max_rel_error": rel_err}


def check_svm(model, U_train, n_examples=5):
    """The fitted SVC must agree with a per-example evaluation of score = w . u + b and
    predict class 1 exactly when score > 0: this is what lets us draw its boundary
    from coef_ and intercept_ later."""
    w, b = model.coef_[0], float(model.intercept_[0])
    U5 = U_train[:n_examples]
    scores_one = np.array([b + sum(w[j] * u[j] for j in range(len(w))) for u in U5])
    score_diff = float(np.max(np.abs(model.decision_function(U5) - scores_one)))
    labels_equal = bool(np.array_equal(model.predict(U5), (scores_one > 0).astype(int)))
    assert score_diff < 1e-9 and labels_equal, (score_diff, labels_equal)
    return {"max_abs_diff_score": score_diff, "same_predicted_labels": labels_equal,
            "classes": model.classes_.tolist()}
