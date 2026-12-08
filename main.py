"""Reproduce the homework results with one command:  python main.py

Stages
  1. implementation checks (Section 4) for both hand-written models;
  2. logistic regression: Experiment A (original inputs) and B (mapped features);
  3. ReLU network: Experiment A, every (h, lambda) trained with seeds 0, 1, 2;
  4. linear SVM (sklearn SVC): Experiment A, every C;
  5. Experiment C: the models selected on VALIDATION are frozen, and only then
     evaluated once on the test split; results table and report figures.

Stages 1-4 run dataset by dataset and never evaluate a model on the test split. Every output file
is written to current_results/ (see save_results for the list) and the figures to
current_results/figures/. The submitted results are in results_reference/, which this
script never modifies; `python tools/compare_results.py check` compares the two folders.
A typical run takes well under a minute on a laptop.
"""
import csv
import json
import platform

import numpy as np

from src import config
from src.checks import check_logistic, check_network, check_standardized, check_svm
from src.console import Progress, Status, bold, dataset_summary, dim, final_table, overview
from src.data import FEATURE_MAPS, check_raw, load_dataset, prepare
from src.evaluation import evaluate_frozen, markdown_table
from src.logistic_regression import LogisticRegression
from src.neural_network import NeuralNetwork
from src.plots import decision_regions, seed_regions, training_curves
from src.svm_model import describe_svm, fit_svm, select_svm
from src.training import select_logistic, select_network, train

CHECK_SEED = 12345   # random parameters used only inside the implementation checks

# Final metrics copied from the last recorded step of every training run.
FINAL_KEYS = ("train_objective", "train_ce", "train_error", "val_ce", "val_error")


def write_csv(path, rows):
    """Write a list of dicts with the same keys as a UTF-8 CSV file (header = keys of the first row)."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _rounded(params):
    """Parameter snapshot with 7 significant digits (enough for drawing boundaries)."""
    def r(v):
        return [r(x) for x in v] if isinstance(v, list) else float(f"{v:.7g}")
    return {k: r(v) for k, v in params.items()}


def snapshot_recorder(store, key):
    """Callback for train(): keeps the parameters at every recorded step in store[key]."""
    store[key] = []
    return lambda step, model: store[key].append({"step": step, **_rounded(model.parameters())})


def summarize_run(run, n_val):
    """Final (last-iterate) metrics, status and timing of one training run."""
    objectives = [h["train_objective"] for h in run["history"]]
    return {
        "status": run["status"],
        "steps_done": run["steps_done"],
        **{k: run["final"][k] for k in FINAL_KEYS},
        # integer number of validation mistakes: lets the selection detect exact ties
        "val_errors_count": int(round(run["final"]["val_error"] * n_val)),
        # gradient descent with a small enough step should never increase the objective
        "objective_never_increased": bool(np.all(np.diff(objectives) <= 1e-12)),
        "time_total_s": run["time_total_s"],
        "time_updates_only_s": run["time_updates_only_s"],
    }


# ============================================================ Experiments A and B
def run_logistic(name, features, U, y, progress, snapshots):
    """Train one logistic model per lambda; lambda is chosen on validation (tie -> larger lambda).

    U, y are the prepared splits of one feature set ("original" or "phi_<dataset>").
    Returns (candidates, history rows, parameters by lambda, trained models by lambda, chosen candidate).
    """
    candidates, history_rows, models, trained = [], [], {}, {}
    for lam in config.LOGISTIC_LAMBDAS:
        progress.start(f"{name} · logistic {features} · λ={lam:g}")
        model = LogisticRegression(n_features=U["train"].shape[1], lam=lam, lr=config.LOGISTIC_LR)
        run = train(model, U["train"], y["train"], U["val"], y["val"],
                    on_log=snapshot_recorder(snapshots, f"{name}|logistic|{features}|lam={lam}"))
        candidates.append({"dataset": name, "features": features, "lam": lam,
                           **summarize_run(run, len(y["val"]))})
        history_rows += [{"dataset": name, "features": features, "lam": lam, **h} for h in run["history"]]
        models[str(lam)] = model.parameters()
        trained[lam] = model
        progress.finish()
    chosen = select_logistic(candidates)
    for c in candidates:
        c["selected"] = chosen is not None and c["lam"] == chosen["lam"]
    return candidates, history_rows, models, trained, chosen


def run_network(name, U, y, progress, snapshots):
    """Train every (h, lambda) with seeds 0, 1, 2, each initialized from scratch.

    The configuration is chosen on the mean validation error over the seeds.
    Returns (one row per run, one row per configuration, history rows,
    parameters by run, trained models by (h, lambda, seed), chosen configuration).
    """
    runs, configs, history_rows, models, trained = [], [], [], {}, {}
    for h in config.NETWORK_HIDDEN:
        for lam in config.NETWORK_LAMBDAS:
            seed_rows = []
            for seed in config.NETWORK_SEEDS:
                progress.start(f"{name} · network h={h} λ={lam:g} seed {seed}")
                model = NeuralNetwork(n_features=U["train"].shape[1], hidden=h, lam=lam,
                                      lr=config.NETWORK_LR, seed=seed)
                run = train(model, U["train"], y["train"], U["val"], y["val"],
                            on_log=snapshot_recorder(snapshots, f"{name}|network|h={h}|lam={lam}|seed={seed}"))
                seed_rows.append({"dataset": name, "h": h, "lam": lam, "seed": seed,
                                  **summarize_run(run, len(y["val"])),
                                  "dead_units_final": model.dead_units(U["train"])})
                history_rows += [{"dataset": name, "h": h, "lam": lam, "seed": seed, **r}
                                 for r in run["history"]]
                models[f"h={h},lam={lam},seed={seed}"] = model.parameters()
                trained[(h, lam, seed)] = model
                progress.finish()
            # one summary row per configuration: mean and spread over the seeds
            summary = {"dataset": name, "h": h, "lam": lam,
                       "all_runs_finished": all(r["status"] == "ok" for r in seed_rows),
                       "val_errors_count_total": sum(r["val_errors_count"] for r in seed_rows)}
            for key in FINAL_KEYS + ("time_total_s",):
                values = np.array([r[key] for r in seed_rows])
                summary[f"{key}_mean"] = float(values.mean())
                summary[f"{key}_std_ddof1"] = float(values.std(ddof=1))   # spread over the 3 seeds
            summary["val_error_per_seed"] = " ".join(f"{r['val_error']:.4f}" for r in seed_rows)
            summary["dead_units_per_seed"] = " ".join(str(r["dead_units_final"]) for r in seed_rows)
            runs += seed_rows
            configs.append(summary)
    chosen = select_network(configs)
    for c in configs + runs:
        c["selected"] = chosen is not None and (c["h"], c["lam"]) == (chosen["h"], chosen["lam"])
    return runs, configs, history_rows, models, trained, chosen


def run_svm(name, U, y, progress):
    """Fit one SVC per C on the standardized original inputs; C is chosen on validation
    (tie -> smaller C). Also returns the prediction check of the first fitted model."""
    candidates, models, trained, check = [], {}, {}, None
    for C in config.SVM_C:
        progress.start(f"{name} · SVM C={C:g}")
        model, fit_time = fit_svm(U["train"], y["train"], C)
        if check is None:
            check = check_svm(model, U["train"])
        candidates.append(describe_svm(model, U, y, name, C, fit_time))
        models[str(C)] = {"coef": model.coef_[0].tolist(), "intercept": float(model.intercept_[0]),
                          "support": model.support_.tolist()}   # indices of the support vectors in X_train
        trained[C] = model
        progress.finish()
    chosen = select_svm(candidates)
    for c in candidates:
        c["selected"] = c["C"] == chosen["C"]
    return candidates, models, trained, chosen, check


def total_runs():
    """Number of trainings/fits in the whole pipeline (the length of the progress bar)."""
    per_dataset = {name: len(config.LOGISTIC_LAMBDAS) * (1 + (name in FEATURE_MAPS))
                   + len(config.NETWORK_HIDDEN) * len(config.NETWORK_LAMBDAS) * len(config.NETWORK_SEEDS)
                   + len(config.SVM_C) for name in config.DATASETS}
    return sum(per_dataset.values())


# ============================================================ Experiment C helpers
def predictor(entry, index=0):
    """Map RAW input points to labels with the entry's own feature map and standardizer."""
    model, scaler, fmap = entry["models"][index], entry["scaler"], entry["fmap"]
    return lambda X: model.predict(scaler.transform(fmap(X) if fmap is not None else X))


def report_figures(frozen, raw, log_hist, net_hist, seed_panels, out_dir):
    """Draw the three report figures.

    decision_regions: the frozen selected models, one row per dataset, one panel per model
    family (the network panel shows seed 0). training_curves: logistic regression and the
    three network seeds on config.CURVES_DATASET, from the histories recorded during training.
    seed_regions: every seed of config.SEED_FIGURE_CONFIG on config.SEED_FIGURE_DATASETS,
    with its validation error (seed_panels, collected during training).
    """
    rows = []
    for name in config.DATASETS:
        e = {x["family"]: x for x in frozen[name]}
        cells = [(f"Logistic ({e['logistic']['hyper']})", predictor(e["logistic"]))]
        if "logistic_phi" in e:
            cells.append((f"Logistic + $\\phi$ ({e['logistic_phi']['hyper']})", predictor(e["logistic_phi"])))
        else:   # the assignment defines no feature map for the linear dataset
            cells.append(("mapped features\nnot required for linear", None))
        cells.append((f"Linear SVM ({e['svm']['hyper']})", predictor(e["svm"])))
        cells.append((f"Network {e['network']['hyper']}, seed 0", predictor(e["network"], 0)))
        rows.append((name, raw[name]["X_train"], raw[name]["y_train"], cells))
    decision_regions(rows, out_dir)

    name = config.CURVES_DATASET
    e = {x["family"]: x for x in frozen[name]}
    lam = e["logistic"]["lam"]
    log_curve = [h for h in log_hist if h["dataset"] == name and h["features"] == "original" and h["lam"] == lam]
    h_sel, lam_sel = e["network"]["h"], e["network"]["lam"]
    net_curves = [(f"network h={h_sel}, λ={lam_sel:g}, seed {s}",
                   [h for h in net_hist if h["dataset"] == name and h["h"] == h_sel and h["lam"] == lam_sel
                    and h["seed"] == s]) for s in config.NETWORK_SEEDS]
    training_curves(name, (f"logistic, λ={lam:g}", log_curve), net_curves, out_dir)

    h_fig, lam_fig = config.SEED_FIGURE_CONFIG
    seed_regions([(n, raw[n]["X_train"], raw[n]["y_train"], seed_panels[n]) for n in config.SEED_FIGURE_DATASETS],
                 out_dir, f"network_h{h_fig}_seeds")


# ============================================================ main
def main():
    """Run the whole pipeline (see the module docstring) and print a summary."""
    import time
    t_start = time.perf_counter()
    config.RESULTS_DIR.mkdir(exist_ok=True)
    rng_checks = np.random.default_rng(CHECK_SEED)
    checks, selection, snapshots, frozen, raw, seed_panels = {}, {}, {}, {}, {}, {}
    log_cands, log_hist, log_models = [], [], {}
    net_runs, net_configs, net_hist, net_models = [], [], [], {}
    svm_cands, svm_models = [], {}

    print(bold("\nHomework ML: implementation checks, Experiments A and B (selection on validation), Experiment C\n"))
    progress = Progress(total_runs())
    for name in config.DATASETS:
        data = load_dataset(name)
        raw[name] = {"X_train": data["X_train"], "y_train": data["y_train"]}   # for the figures
        checks[name] = {"raw_splits": check_raw(data)}
        # frozen[name] collects, for every model family, the model selected on validation
        # together with everything Experiment C needs to evaluate it later
        frozen[name] = []

        # ---- logistic regression: original inputs (Exp. A) and mapped features (Exp. B)
        feature_sets = [("original", None)]
        if name in FEATURE_MAPS:
            feature_sets.append((f"phi_{name}", FEATURE_MAPS[name]))
        for features, fmap in feature_sets:
            U, y, scaler = prepare(data, fmap)
            checks[name][features] = {"standardized_train": check_standardized(U["train"]),
                                      "logistic": check_logistic(U["train"], y["train"], rng_checks)}
            cands, hist, mods, trained, chosen = run_logistic(name, features, U, y, progress, snapshots)
            log_cands += cands
            log_hist += hist
            log_models.setdefault(name, {})[features] = {"standardizer": scaler.to_dict(), "by_lambda": mods}
            selection.setdefault(name, {})[f"logistic_{features}"] = {"lam": chosen["lam"]}
            frozen[name].append({
                "family": "logistic" if fmap is None else "logistic_phi",
                "label": "Logistic regression" if fmap is None else f"Logistic regression, {features}",
                "hyper": f"λ={chosen['lam']:g}", "lam": chosen["lam"], "models": [trained[chosen["lam"]]],
                "seeds": [None], "U": U, "y": y, "scaler": scaler, "fmap": fmap,
                "times": [chosen["time_total_s"]], "times_updates": [chosen["time_updates_only_s"]],
                "time_note": "1000 GD updates, diagnostics included"})

        # ---- ReLU network on the standardized original inputs (Exp. A)
        U, y, scaler = prepare(data)
        checks[name]["original"]["network"] = [check_network(U["train"], y["train"], h, rng_checks)
                                               for h in config.NETWORK_HIDDEN]
        runs, configs, hist, mods, trained, chosen = run_network(name, U, y, progress, snapshots)
        net_runs += runs
        net_configs += configs
        net_hist += hist
        net_models[name] = {"standardizer": scaler.to_dict(), "runs": mods}
        if name in config.SEED_FIGURE_DATASETS:   # every seed of one configuration, for a report figure
            h_fig, lam_fig = config.SEED_FIGURE_CONFIG
            seed_panels[name] = [
                (f"seed {r['seed']}: {100 * r['val_error']:.2f}%",
                 lambda X, m=trained[(h_fig, lam_fig, r["seed"])], sc=scaler: m.predict(sc.transform(X)))
                for r in runs if (r["h"], r["lam"]) == (h_fig, lam_fig)]
        selection[name]["network"] = {"h": chosen["h"], "lam": chosen["lam"]}
        chosen_runs = [r for r in runs if r["selected"]]
        frozen[name].append({
            "family": "network", "label": "ReLU network",
            "hyper": f"h={chosen['h']}, λ={chosen['lam']:g}", "h": chosen["h"], "lam": chosen["lam"],
            "models": [trained[(chosen["h"], chosen["lam"], s)] for s in config.NETWORK_SEEDS],
            "seeds": list(config.NETWORK_SEEDS), "U": U, "y": y, "scaler": scaler, "fmap": None,
            "times": [r["time_total_s"] for r in chosen_runs],
            "times_updates": [r["time_updates_only_s"] for r in chosen_runs],
            "time_note": "1000 GD updates, diagnostics included (mean over seeds)"})

        # ---- linear SVM on the same standardized original inputs (Exp. A)
        cands, mods, trained, chosen, svm_check = run_svm(name, U, y, progress)
        checks[name]["original"]["svm"] = svm_check
        svm_cands += cands
        svm_models[name] = {"standardizer": scaler.to_dict(), "by_C": mods}
        selection[name]["svm"] = {"C": chosen["C"]}
        frozen[name].append({
            "family": "svm", "label": "Linear SVM", "hyper": f"C={chosen['C']:g}",
            "models": [trained[chosen["C"]]], "seeds": [None], "U": U, "y": y, "scaler": scaler, "fmap": None,
            "times": [chosen["fit_time_s"]], "times_updates": None,
            "time_note": "libsvm fit, not comparable with the GD loops"})
    elapsed = progress.close()

    # ---- every choice is now frozen: Experiment C evaluates the models on the test split for the first time
    with Status("Experiment C: evaluating the selected models on the test split"):
        test_detail, final_rows = evaluate_frozen(frozen)

    out = config.RESULTS_DIR
    with Status(f"Saving the results to {out.name}/"):
        save_results(out, checks, log_cands, log_hist, log_models, net_runs, net_configs, net_hist, net_models,
                     svm_cands, svm_models, snapshots, selection, test_detail, final_rows)
    with Status(f"Report figures (decision regions, training curves on {config.CURVES_DATASET}, "
                f"seeds of h={config.SEED_FIGURE_CONFIG[0]})"):
        report_figures(frozen, raw, log_hist, net_hist, seed_panels, out / "figures")
    dashboard = rebuild_dashboard()
    total = time.perf_counter() - t_start
    write_environment(out, total)
    print()

    # ---- console summary (the same numbers are in the files written above)
    n_checks = sum(1 for v in checks.values() for k in v if k != "raw_splits")
    print(f"  Implementation checks passed ({n_checks} feature sets, 3 datasets). "
          f"No failed run: {all(r['status'] == 'ok' for r in net_runs + log_cands)}.\n")
    for name in config.DATASETS:
        dataset_summary(name, log_cands, net_configs, svm_cands)
    overview(log_cands, net_configs, svm_cands, config.DATASETS)
    final_table(final_rows)
    print(dim(f"\n  {total_runs()} trainings in {elapsed:.1f} s, full run in {total:.1f} s · "
              f"results in {out} · figures in {out / 'figures'}"))
    if config.REFERENCE_DIR.exists():
        print(dim(f"  To compare this run with the submitted results in {config.REFERENCE_DIR.name}/: "
                  "python tools/compare_results.py check"))
    if dashboard is not None:
        print(dim(f"  Dashboard updated: {dashboard} (reload the page in the browser)"))
    print()


def save_results(out, checks, log_cands, log_hist, log_models, net_runs, net_configs, net_hist, net_models,
                 svm_cands, svm_models, snapshots, selection, test_detail, final_rows):
    """Write every machine-readable result to `out` (current_results/):

    checks.json               outcome of the implementation checks (Section 4)
    logistic_candidates.csv   final metrics of every logistic model (one row per feature set and lambda)
    logistic_history.csv      diagnostics every 10 updates of every logistic model
    logistic_models.json      standardizer and final parameters of every logistic model
    network_runs.csv          final metrics of every network run (one row per h, lambda, seed)
    network_configs.csv       mean and std over the seeds of every (h, lambda), used for the selection
    network_history.csv       diagnostics every 10 updates of every network run
    network_models.json       standardizer and final parameters of every network run
    svm_candidates.csv        final metrics of every SVM (one row per C)
    svm_models.json           w, b and support-vector indices of every SVM
    selection.json            the hyperparameters selected on validation
    test_evaluation.csv       Experiment C, one row per selected trained model (each network seed)
    final_table.csv / .md     Experiment C, the results table of the report
    parameter_snapshots.json  parameters at every recorded step (only for the optional dashboard)
    """
    (out / "checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    write_csv(out / "logistic_candidates.csv", log_cands)
    write_csv(out / "logistic_history.csv", log_hist)
    (out / "logistic_models.json").write_text(json.dumps(log_models, indent=2), encoding="utf-8")
    write_csv(out / "network_runs.csv", net_runs)
    write_csv(out / "network_configs.csv", net_configs)
    write_csv(out / "network_history.csv", net_hist)
    (out / "network_models.json").write_text(json.dumps(net_models, indent=2), encoding="utf-8")
    write_csv(out / "svm_candidates.csv", svm_cands)
    (out / "svm_models.json").write_text(json.dumps(svm_models), encoding="utf-8")   # long support-vector lists
    if (config.ROOT / "dashboard").exists():   # used only by the optional dashboard
        (out / "parameter_snapshots.json").write_text(json.dumps(snapshots, separators=(",", ":")), encoding="utf-8")
    (out / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    write_csv(out / "test_evaluation.csv", test_detail)
    write_csv(out / "final_table.csv", final_rows)
    (out / "final_table.md").write_text(markdown_table(final_rows) + "\n", encoding="utf-8")


def write_environment(out, total_runtime_s):
    """Machine, package versions, seeds and wall-clock time of this run (asked by the README)."""
    import os
    import sys
    from importlib.metadata import PackageNotFoundError, version

    def ver(name):
        """Installed version of package `name`, or None if it is not installed."""
        try:
            return version(name)
        except PackageNotFoundError:
            return None
    info = {
        "python": platform.python_version(), "implementation": platform.python_implementation(),
        "packages": {n: ver(n) for n in ("numpy", "matplotlib", "scikit-learn", "scipy")},
        "system": f"{platform.system()} {platform.release()}", "machine": platform.machine(),
        "processor": platform.processor() or None, "cpu_count": os.cpu_count(),
        "command": f"python {' '.join(sys.argv)}",
        "total_runtime_s": round(total_runtime_s, 1),
        "check_seed": CHECK_SEED, "network_seeds": list(config.NETWORK_SEEDS),
        "curves_dataset": config.CURVES_DATASET,
    }
    (out / "environment.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


def rebuild_dashboard():
    """Regenerate the optional exploration dashboard, if its folder is present.

    The dashboard is not part of the deliverables: without the dashboard/ folder this
    step is skipped, and a failure here never invalidates the results already saved.
    Returns the path of the page, or None if it was not (re)built.
    """
    builder = config.ROOT / "dashboard" / "build_dashboard.py"
    if not builder.exists():
        return None
    import importlib.util
    try:
        with Status("Updating the interactive dashboard"):
            # load dashboard/build_dashboard.py as a module (dashboard/ is not a package)
            spec = importlib.util.spec_from_file_location("build_dashboard", builder)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module.main(verbose=False)
    except Exception as exc:  # the dashboard is optional: report and continue
        print(f"  Dashboard not updated ({type(exc).__name__}: {exc})")
        return None


if __name__ == "__main__":
    main()
