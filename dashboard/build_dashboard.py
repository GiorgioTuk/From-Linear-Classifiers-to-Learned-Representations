"""Build dashboard/dashboard.html, an interactive view of everything in current_results/.

Usage (after `python main.py`):  python dashboard/build_dashboard.py
Then open dashboard/dashboard.html in a browser. The page is self-contained (no
internet, no extra packages). It shows TRAINING points and training/validation
metrics only: the test split is never used here.
This is an exploration aid, not part of the required deliverables.
"""
import csv
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))   # make the project's `src` package importable

from src import config  # noqa: E402
from src.data import FEATURE_MAPS, load_dataset  # noqa: E402

R = config.RESULTS_DIR
METRICS = ("train_objective", "train_ce", "train_error", "val_ce", "val_error")


def sig(x, digits=5):
    """x rounded to `digits` significant digits: keeps the page small without visible loss."""
    return float(f"{float(x):.{digits}g}")


def read_csv(name):
    """A CSV file of current_results/ as a list of dicts (every value is a string)."""
    with open(R / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def history(rows, **match):
    """Training history of one run, selected from a history CSV by its identifying columns.

    Returns (steps, {metric: values}), sorted by step.
    """
    rows = [r for r in rows if all(_eq(r[k], v) for k, v in match.items())]
    rows.sort(key=lambda r: int(r["step"]))
    return [int(r["step"]) for r in rows], {m: [sig(r[m]) for r in rows] for m in METRICS}


def _eq(text, value):
    """Compare a CSV cell (a string) with a Python value: numerically for numbers, as text otherwise."""
    return math.isclose(float(text), float(value)) if isinstance(value, (int, float)) else text == value


def main(verbose=True):
    """Collect the results into one JSON object and embed it into template.html.

    The object (DATA in the page) has, for every dataset, the training points, and for
    every candidate configuration its final metrics, its selection flag and the keys of
    its runs; every gradient-descent run has its metric history and its parameters at
    every recorded step. Returns the path of the written page.
    """
    snaps = json.loads((R / "parameter_snapshots.json").read_text(encoding="utf-8"))
    log_models = json.loads((R / "logistic_models.json").read_text(encoding="utf-8"))
    net_models = json.loads((R / "network_models.json").read_text(encoding="utf-8"))
    svm_models = json.loads((R / "svm_models.json").read_text(encoding="utf-8"))
    log_cands, net_configs = read_csv("logistic_candidates.csv"), read_csv("network_configs.csv")
    svm_cands = read_csv("svm_candidates.csv")
    log_hist, net_hist = read_csv("logistic_history.csv"), read_csv("network_history.csv")

    data = {"bayes": config.BAYES_ERROR, "log2": math.log(2), "n_steps": config.N_STEPS,
            "datasets": {}, "runs": {}, "configs": {}}
    for name in config.DATASETS:
        d = load_dataset(name)
        X, y = d["X_train"], d["y_train"]                  # training split only
        lo, hi = X.min(axis=0) - 0.3, X.max(axis=0) + 0.3
        data["datasets"][name] = {"x1": [round(float(v), 4) for v in X[:, 0]],
                                  "x2": [round(float(v), 4) for v in X[:, 1]],
                                  "y": [int(v) for v in y],
                                  "lim": [float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1])]}
        cfgs = {"logistic": [], "logistic_phi": [], "network": [], "svm": []}

        # logistic regression: one configuration (and one run) per feature set and lambda
        feature_sets = ["original"] + ([f"phi_{name}"] if name in FEATURE_MAPS else [])
        for features in feature_sets:
            model_id = "logistic" if features == "original" else "logistic_phi"
            std = log_models[name][features]["standardizer"]
            for lam in config.LOGISTIC_LAMBDAS:
                key = f"{name}|logistic|{features}|lam={lam}"
                steps, hist = history(log_hist, dataset=name, features=features, lam=lam)
                data["runs"][key] = {"kind": "logistic", "phi": None if features == "original" else name,
                                     "std": std, "steps": steps, "hist": hist, "params": snaps[key]}
                cand = next(c for c in log_cands if c["dataset"] == name and c["features"] == features
                            and _eq(c["lam"], lam))
                cfgs[model_id].append({
                    "id": f"lam={lam}", "label": f"λ = {lam:g}", "selected": cand["selected"] == "True",
                    "runs": [key], "train_error": sig(cand["train_error"]), "val_error": sig(cand["val_error"]),
                    "val_ce": sig(cand["val_ce"])})

        # ReLU network: one configuration per (h, lambda), with one run per seed
        std = net_models[name]["standardizer"]
        for h in config.NETWORK_HIDDEN:
            for lam in config.NETWORK_LAMBDAS:
                keys = []
                for seed in config.NETWORK_SEEDS:
                    key = f"{name}|network|h={h}|lam={lam}|seed={seed}"
                    steps, hist = history(net_hist, dataset=name, h=h, lam=lam, seed=seed)
                    data["runs"][key] = {"kind": "network", "phi": None, "std": std, "steps": steps,
                                         "hist": hist, "params": snaps[key]}
                    keys.append(key)
                c = next(c for c in net_configs if c["dataset"] == name and _eq(c["h"], h) and _eq(c["lam"], lam))
                cfgs["network"].append({
                    "id": f"h={h},lam={lam}", "label": f"h = {h}, λ = {lam:g}", "selected": c["selected"] == "True",
                    "runs": keys, "train_error": sig(c["train_error_mean"]), "val_error": sig(c["val_error_mean"]),
                    "val_error_std": sig(c["val_error_std_ddof1"]), "val_ce": sig(c["val_ce_mean"]),
                    "per_seed": [sig(v) for v in c["val_error_per_seed"].split()]})

        # linear SVM: one configuration per C, no runs (only the final w, b and support vectors)
        std = svm_models[name]["standardizer"]
        for C in config.SVM_C:
            c = next(c for c in svm_cands if c["dataset"] == name and _eq(c["C"], C))
            m = svm_models[name]["by_C"][str(C)]
            cfgs["svm"].append({
                "id": f"C={C}", "label": f"C = {C:g}", "selected": c["selected"] == "True",
                "svm": {"coef": m["coef"], "intercept": m["intercept"], "std": std,
                        "support": m.get("support", [])},
                "train_error": sig(c["train_error"]), "val_error": sig(c["val_error"]), "val_ce": None,
                "n_sv": int(c["n_support_vectors"]), "w_norm": sig(c["w_norm"])})
        data["configs"][name] = cfgs

    # the page is the template with the data pasted in place of its placeholder
    template = (HERE / "template.html").read_text(encoding="utf-8")
    out = HERE / "dashboard.html"
    out.write_text(template.replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":"))), encoding="utf-8")
    if verbose:
        print(f"Dashboard written to {out}  ({out.stat().st_size / 1e6:.1f} MB). Open it in a browser.")
    return out


if __name__ == "__main__":
    main()
