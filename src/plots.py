"""Report figures: decision regions of the selected models, training curves of the selected
models on one noisy dataset, and decision regions of every seed of the small network."""
import os
import tempfile
from pathlib import Path

# matplotlib needs a writable cache folder: use a temporary one if none is configured.
# "Agg" draws to files only, so the figures are made without opening any window.
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "ml-homework-matplotlib"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .config import BAYES_ERROR, N_STEPS  # noqa: E402

CLASS_COLORS = ("#2a78d6", "#eb6834")           # class 0 blue, class 1 orange (all figures)
REGION_COLORS = ("#dce9f8", "#fbe3d8")          # pale versions for the predicted regions
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e3e2de"   # text and lines, secondary text, grid
SEED_COLORS = ("#2a78d6", "#1baf7a", "#eb6834")  # network seeds 0, 1, 2 in the training curves

# Small fonts for figures that are printed at about page width; TrueType fonts in the PDFs.
plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5, "axes.edgecolor": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "pdf.fonttype": 42, "svg.fonttype": "none",
})


def _save(fig, out_dir, name):
    """Save `fig` as name.pdf (for the report) and name.png, then free its memory.
    The PDF creation date is left out, so a re-run does not change the file only because of the date."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=200, bbox_inches="tight", metadata=None if ext == "png" else {"CreationDate": None})
    plt.close(fig)


def _limits(X, margin=0.3):
    """Axis limits (lower corner, upper corner) enclosing the points X with a small margin."""
    lo, hi = X.min(axis=0) - margin, X.max(axis=0) + margin
    return lo, hi


def _grid(X, resolution):
    """Axis limits around the points X and a square prediction grid over them:
    returns (lo, hi, gx, gy, G) with G the grid points as rows (resolution**2, 2)."""
    lo, hi = _limits(X)
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], resolution), np.linspace(lo[1], hi[1], resolution))
    return lo, hi, gx, gy, np.column_stack([gx.ravel(), gy.ravel()])


def _draw_regions(ax, grid, predict, X, y, point_size, line_width):
    """Shade the predicted regions of `predict` on the grid, draw the boundary when both
    classes are predicted (a constant classifier has none), and plot the points X, y."""
    _, _, gx, gy, G = grid
    Z = predict(G).reshape(gx.shape)                # predicted label at every grid point
    ax.contourf(gx, gy, Z, levels=[-0.5, 0.5, 1.5], colors=REGION_COLORS)
    if 0 < Z.mean() < 1:                            # both classes present: draw the boundary
        ax.contour(gx, gy, Z, levels=[0.5], colors=INK, linewidths=line_width)
    for cls in (0, 1):
        m = y == cls
        ax.scatter(X[m, 0], X[m, 1], s=point_size, color=CLASS_COLORS[cls], alpha=0.45, linewidths=0,
                   rasterized=True)


def decision_regions(panels, out_dir, resolution=400):
    """panels: list of rows, one per dataset: (dataset, X_train, y_train, [(title, predict or None), ...]).

    `predict` maps RAW input points (m, 2) to labels in {0, 1}; it applies the model's own
    stored transformation (feature map and standardizer). Every panel of a row shares the
    axis limits of that dataset. A constant classifier is drawn without a boundary curve.
    """
    n_rows, n_cols = len(panels), max(len(p[3]) for p in panels)
    fig, axs = plt.subplots(n_rows, n_cols, figsize=(2.15 * n_cols, 2.2 * n_rows), squeeze=False,
                            constrained_layout=True)
    for r, (name, X, y, cells) in enumerate(panels):
        grid = _grid(X, resolution)
        lo, hi = grid[0], grid[1]
        for c in range(n_cols):
            ax = axs[r, c]
            if c >= len(cells) or cells[c][1] is None:
                ax.axis("off")
                if c < len(cells):
                    ax.text(0.5, 0.5, cells[c][0], ha="center", va="center", color=INK2, transform=ax.transAxes)
                continue
            title, predict = cells[c]
            _draw_regions(ax, grid, predict, X, y, point_size=1.2, line_width=1.0)
            ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), aspect="equal", title=title)
            ax.tick_params(length=2, labelsize=7)
            if r == n_rows - 1:
                ax.set_xlabel("$x_1$")
            if c == 0:
                ax.set_ylabel(f"{name}\n$x_2$")
    handles = [plt.Line2D([], [], marker="o", ls="", color=CLASS_COLORS[k], label=f"class {k}") for k in (0, 1)]
    handles.append(plt.Line2D([], [], color=INK, lw=1.0, label="decision boundary"))
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.03))
    _save(fig, out_dir, "decision_regions")


def training_curves(dataset, logistic, network_runs, out_dir):
    """Training curves of the selected models on `dataset`. logistic = (label, history);
    network_runs = [(label, history)] per seed.
    Each history is a list of dicts with step and the four recorded quantities."""
    panels = [("train_objective", "Regularized training objective"),
              ("val_ce", "Validation cross-entropy (unregularized)"),
              ("train_error", "Training classification error"),
              ("val_error", "Validation classification error")]
    fig, axs = plt.subplots(1, 4, figsize=(11.0, 2.6), constrained_layout=True)
    for ax, (key, title) in zip(axs, panels):
        label, hist = logistic
        ax.plot([h["step"] for h in hist], [h[key] for h in hist], color=INK, lw=1.4, label=label)
        for (lab, hist_s), col in zip(network_runs, SEED_COLORS):
            ax.plot([h["step"] for h in hist_s], [h[key] for h in hist_s], color=col, lw=1.2, label=lab)
        if key.endswith("error"):
            ax.axhline(BAYES_ERROR[dataset], color=INK2, ls="--", lw=0.8, label="Bayes error")
            ax.set_ylim(0, None)
        else:
            ax.axhline(np.log(2), color=INK2, ls=":", lw=0.8, label="log 2")
        ax.set(title=title, xlabel="updates", xlim=(0, N_STEPS))
        ax.grid(color=GRID, lw=0.6)
    # one shared legend: the curves and the Bayes line from an error panel, plus the log 2 line
    handles, labels = axs[2].get_legend_handles_labels()
    extra_h, extra_l = axs[0].get_legend_handles_labels()
    handles.append(extra_h[-1]); labels.append(extra_l[-1])
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), bbox_to_anchor=(0.5, -0.12))
    fig.suptitle(f"Training curves on {dataset} (selected models)", fontsize=9.5)
    _save(fig, out_dir, f"training_curves_{dataset}")


def seed_regions(panels, out_dir, name, resolution=300):
    """Decision regions of every seed of one network configuration, sized for one column of
    the report. panels: rows (dataset, X_train, y_train, [(title, predict), ...]) as in
    decision_regions; one panel per seed, no axis ticks, the dataset name on the left."""
    n_rows, n_cols = len(panels), max(len(p[3]) for p in panels)
    fig, axs = plt.subplots(n_rows, n_cols, figsize=(1.17 * n_cols, 1.27 * n_rows), squeeze=False,
                            constrained_layout=True)
    for r, (dataset, X, y, cells) in enumerate(panels):
        grid = _grid(X, resolution)
        lo, hi = grid[0], grid[1]
        for c, (title, predict) in enumerate(cells):
            ax = axs[r, c]
            _draw_regions(ax, grid, predict, X, y, point_size=0.4, line_width=0.8)
            ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), aspect="equal", xticks=[], yticks=[])
            ax.set_title(title, fontsize=7.5, pad=2)
            if c == 0:
                ax.set_ylabel(dataset, fontsize=7.5)
    _save(fig, out_dir, name)
