"""Loading, format checks, training-only standardization and the two feature maps."""
import numpy as np

from .config import DATA_DIR, SPLITS, SPLIT_SIZES


def load_dataset(name, data_dir=DATA_DIR):
    """Return a dict with X_train, y_train, X_val, y_val, X_test, y_test (raw arrays)."""
    with np.load(data_dir / f"{name}.npz", allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def check_raw(data):
    """Implementation check 1: split shapes, finite inputs, labels in {0, 1}.

    Raises AssertionError on any problem; returns a small summary for the results file.
    """
    summary = {}
    for split in SPLITS:
        X, y = data[f"X_{split}"], data[f"y_{split}"]
        n = SPLIT_SIZES[split]
        assert X.shape == (n, 2), f"X_{split} has shape {X.shape}"
        assert y.shape == (n,), f"y_{split} has shape {y.shape}"
        assert np.isfinite(X).all(), f"X_{split} contains non-finite values"
        assert np.isin(y, (0, 1)).all(), f"y_{split} has labels outside {{0, 1}}"
        summary[split] = {"n": n, "class1_fraction": float(y.mean())}
    return summary


class Standardizer:
    """u_j = (x_j - mu_j) / s_j, with mu and s computed on the TRAINING split only.

    s uses the population standard deviation (ddof=0); a zero s is replaced by 1.
    The fitted values are kept so that validation, test and plotting grids are mapped
    with exactly the same transformation.
    """

    def fit(self, X):
        """Store the per-column mean and scale of X (the training split); returns self."""
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0, ddof=0)
        self.scale_ = np.where(std == 0, 1.0, std)   # a constant feature keeps scale 1
        return self

    def transform(self, X):
        """Apply the stored transformation to any array with the same columns."""
        return (X - self.mean_) / self.scale_

    def to_dict(self):
        """The fitted values as plain lists, for the JSON results files."""
        return {"mean": self.mean_.tolist(), "scale": self.scale_.tolist()}


# Feature maps of Experiment B: one extra coordinate makes the classes linearly separable
# up to noise (sign of x1 * x2 for xor, squared radius for circles).
def phi_xor(X):
    """(x1, x2) -> (x1, x2, x1 * x2), applied to RAW coordinates."""
    return np.column_stack([X[:, 0], X[:, 1], X[:, 0] * X[:, 1]])


def phi_circles(X):
    """(x1, x2) -> (x1, x2, x1^2 + x2^2), applied to RAW coordinates."""
    return np.column_stack([X[:, 0], X[:, 1], X[:, 0] ** 2 + X[:, 1] ** 2])


FEATURE_MAPS = {"xor": phi_xor, "circles": phi_circles}   # none for linear: it is already separable


def prepare(data, feature_map=None):
    """Optional feature map on raw inputs -> fit standardizer on train -> transform every split.

    Returns (U, y, scaler) where U and y are dicts keyed by split name.
    """
    raw = {s: data[f"X_{s}"] for s in SPLITS}
    if feature_map is not None:
        raw = {s: feature_map(X) for s, X in raw.items()}
    scaler = Standardizer().fit(raw["train"])
    U = {s: scaler.transform(X) for s, X in raw.items()}
    y = {s: data[f"y_{s}"] for s in SPLITS}
    return U, y, scaler
