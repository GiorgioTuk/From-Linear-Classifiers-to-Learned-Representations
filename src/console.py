"""Readable console output: a progress bar while training and a per-dataset summary.

This module is presentation only: nothing here changes a result. Colours and
animations are used only when the output is a terminal that understands ANSI escape
codes (Linux, macOS, Windows Terminal, VS Code; on the old Windows console they are
switched on if possible). In any other case, e.g. when the output is redirected to a
file, plain text is printed instead.
The short notes printed under each model are reading aids, not results for the report.
"""
import math
import os
import sys
import time

from .config import BAYES_ERROR, RESULTS_DIR, SPLIT_SIZES

LOG2 = math.log(2.0)   # cross-entropy of the constant prediction p = 1/2

# Never crash on a character the output encoding cannot represent (e.g. a Windows code
# page when the output is redirected): print a replacement character instead.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")


def _ansi_terminal():
    """True if stdout is a terminal that will interpret ANSI escape codes."""
    if not sys.stdout.isatty():
        return False
    if os.name != "nt":
        return True
    try:   # Windows: ask the console to process ANSI sequences (Windows 10 and later)
        import ctypes
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)                     # STD_OUTPUT_HANDLE
        mode = ctypes.c_uint32()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        return bool(kernel32.SetConsoleMode(handle, mode.value | 0x0004))   # VIRTUAL_TERMINAL_PROCESSING
    except Exception:
        return False


_TTY = _ansi_terminal()   # decided once, at import time


def _style(code):
    """Return a function that wraps text in the ANSI style `code` (or leaves it plain)."""
    return lambda text: f"\033[{code}m{text}\033[0m" if _TTY else str(text)


bold, dim, green, yellow, cyan = _style("1"), _style("2"), _style("32"), _style("33"), _style("36")


def _fit(label, fixed):
    """Shorten `label` so that a line with `fixed` other visible characters fits the terminal
    width: a wrapped line would break the in-place redraw done with carriage returns."""
    import shutil
    room = shutil.get_terminal_size((100, 20)).columns - 1 - fixed
    return label if len(label) <= room else label[:max(room - 1, 0)] + "…"


def _redraw(text):
    """Rewrite the current terminal line: carriage return, text, erase the rest of the line."""
    sys.stdout.write("\r" + text + "\033[K")
    sys.stdout.flush()


def pct(x):
    """A fraction in [0, 1] as a percentage with one decimal, e.g. 0.1083 -> ' 10.8%'."""
    return f"{100 * x:5.1f}%"


# ------------------------------------------------------------------------ progress
class Progress:
    """One bar for the whole pipeline, redrawn in place:  [#####-----] 34/60  label.

    Usage: `start(label)` before a training run, `finish()` after it, `close()` at the
    end (returns the elapsed time in seconds). Nothing is drawn when not on a terminal.
    """

    def __init__(self, total, width=28):
        self.total, self.width, self.done = total, width, 0
        self.start_time = time.perf_counter()

    def _draw(self, label):
        if not _TTY:
            return
        filled = int(self.width * self.done / self.total)
        bar = "█" * filled + "░" * (self.width - filled)
        elapsed = time.perf_counter() - self.start_time
        head = f"  {bar} {self.done:3d}/{self.total}  {elapsed:5.1f}s  "   # visible width without colours
        _redraw(f"  {cyan(bar)} {self.done:3d}/{self.total}  {elapsed:5.1f}s  {_fit(label, len(head))}")

    def start(self, label):
        """Show `label` as the run currently in progress."""
        self._draw(label)

    def finish(self):
        """Count one more completed run (the bar is redrawn at the next start or close)."""
        self.done += 1

    def close(self):
        """Draw the full bar, move to a new line and return the elapsed time in seconds."""
        self._draw("done")
        if _TTY:
            sys.stdout.write("\n\n")
        return time.perf_counter() - self.start_time


# ------------------------------------------------------------------------ status
class Status:
    """`with Status("label"):` shows an animated spinner and the elapsed time while a
    slow step runs, then leaves a "✓ label (x.x s)" line ("✗" if the step raised).
    Plain text when not a terminal."""

    FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

    def __init__(self, label):
        self.label = label

    def _spin(self):
        """Background thread: redraw the spinner every 0.1 s until __exit__ sets the event."""
        import itertools
        for frame in itertools.cycle(self.FRAMES):
            if self._stop.wait(0.1):
                break
            elapsed = time.perf_counter() - self._t0
            label = _fit(self.label, 12)
            dots = "" if label.endswith("…") else "…"
            _redraw(f"  {cyan(frame)} {label}{dots} {dim(f'{elapsed:4.1f} s')}")

    def __enter__(self):
        import threading
        self._t0 = time.perf_counter()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._spin, daemon=True) if _TTY else None
        if self._thread:
            self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._thread:
            self._stop.set()
            self._thread.join()
        elapsed = time.perf_counter() - self._t0
        mark = green("✓") if exc_type is None else yellow("✗")
        line = f"  {mark} {self.label} {dim(f'({elapsed:.1f} s)')}"
        if _TTY:
            _redraw(line)
        else:
            sys.stdout.write(line)
        sys.stdout.write("\n")
        sys.stdout.flush()
        return False   # never swallow an exception raised inside the block


# ------------------------------------------------------------------------ summary
def _near_floor(name, error):
    """True when a validation error is within ~2 standard errors of the Bayes error,
    i.e. indistinguishable from the best achievable error with 2000 validation points."""
    b = BAYES_ERROR[name]
    return error <= b + 2 * math.sqrt(max(b * (1 - b), 0.0) / SPLIT_SIZES["val"]) + 1e-12


def _tie_note(rows, chosen, count_key, rule):
    """If other candidates have the same number of validation mistakes as the chosen one,
    say how many and which tie-breaking rule decided; otherwise return an empty string."""
    others = [r for r in rows if r is not chosen and r.get(count_key) == chosen.get(count_key)]
    return dim(f"tied with {len(others)} → {rule}") if others else ""


def _row(selected, label, columns, note=""):
    """Print one aligned table row; the selected one is starred and green."""
    text = f" {'★' if selected else ' '} {label:<40}" + "".join(columns)
    print((green(text) if selected else text) + (f"  {note}" if note else ""))


def _header(title, columns):
    """Print the bold title of a block followed by its column headers."""
    print("\n   " + bold(f"{title:<40}") + "".join(columns))


def dataset_summary(name, log_cands, net_configs, svm_cands):
    """Validation results of every candidate on one dataset, family by family, with the
    selected candidate starred and a one-line reading aid under each block."""
    floor = BAYES_ERROR[name]
    print(bold(f"━━ {name.upper()} " + "━" * (72 - len(name))))
    print(dim(f"   best achievable error (Bayes error) {pct(floor).strip()}   ·   "
              f"a CE of {LOG2:.3f} = log 2 means 'probability 1/2 for every point'"))

    # logistic regression, one block per feature set (original inputs, then the feature map)
    for features in dict.fromkeys(c["features"] for c in log_cands if c["dataset"] == name):
        rows = [c for c in log_cands if c["dataset"] == name and c["features"] == features]
        title = "LOGISTIC REGRESSION" if features == "original" else f"LOGISTIC REGRESSION + {features}"
        _header(title, [f"{'train err':>10}", f"{'val err':>9}", f"{'val CE':>8}"])
        chosen = next(r for r in rows if r["selected"])
        for r in rows:
            _row(r["selected"], f"λ={r['lam']:g}",
                 [f"{pct(r['train_error']):>10}", f"{pct(r['val_error']):>9}", f"{r['val_ce']:8.3f}"],
                 _tie_note(rows, chosen, "val_errors_count", "the larger λ wins") if r["selected"] else "")
        if abs(chosen["val_ce"] - LOG2) < 5e-3:
            print(yellow("     → CE ≈ log 2: the rule learns nothing (limit of the affine class)"))
        elif _near_floor(name, chosen["val_error"]):
            print(green("     → at the best achievable error" + (": what remains is the label noise"
                                                                 if BAYES_ERROR[name] > 0 else
                                                                 " (separable data, no noise)")))

    # ReLU network: one row per (h, lambda), averaged over the three seeds
    rows = [c for c in net_configs if c["dataset"] == name]
    _header("ReLU NETWORK (mean ± std, 3 seeds)",
            [f"{'train err':>10}", f"{'val err':>13}", f"{'val CE':>8}", "   val err per seed"])
    chosen = next(r for r in rows if r["selected"])
    for r in rows:
        per_seed = "  ".join(pct(float(v)).strip() for v in r["val_error_per_seed"].split())
        _row(r["selected"], f"h={r['h']}, λ={r['lam']:g}",
             [f"{pct(r['train_error_mean']):>10}",
              f"{pct(r['val_error_mean']) + '±' + format(100 * r['val_error_std_ddof1'], '.1f'):>13}",
              f"{r['val_ce_mean']:8.3f}", f"   {per_seed}"],
             _tie_note(rows, chosen, "val_errors_count_total", "the smaller h wins, then the larger λ")
             if r["selected"] else "")
    for r in rows:   # a large spread between seeds points to optimization, not to the model class
        seeds = [float(v) for v in r["val_error_per_seed"].split()]
        if max(seeds) - min(seeds) > 0.05:
            print(yellow(f"     → h={r['h']}, λ={r['lam']:g}: the seeds give very different results "
                         f"({pct(min(seeds)).strip()}–{pct(max(seeds)).strip()}): optimization matters"))
    if _near_floor(name, chosen["val_error_mean"]):
        print(green("     → the selected network is at the best achievable error"))

    # linear SVM: one row per C
    rows = [c for c in svm_cands if c["dataset"] == name]
    _header("LINEAR SVM (sklearn SVC)", [f"{'train err':>10}", f"{'val err':>9}", f"{'|w|':>8}", f"{'#SV':>7}"])
    chosen = next(r for r in rows if r["selected"])
    for r in rows:
        _row(r["selected"], f"C={r['C']:g}",
             [f"{pct(r['train_error']):>10}", f"{pct(r['val_error']):>9}", f"{r['w_norm']:8.3f}",
              f"{r['n_support_vectors']:7d}"],
             _tie_note(rows, chosen, "val_errors_count", "the smaller C wins") if r["selected"] else "")
    if chosen["constant_on_train"]:
        print(yellow("     → w ≈ 0: constant classifier, no boundary to draw"))
    elif chosen["val_error"] > 0.4:
        print(yellow("     → a straight line is not enough: same failure as logistic regression (limit of the class)"))
    print()


def overview(log_cands, net_configs, svm_cands, datasets):
    """One table with the selected model of every family, on validation only."""
    def sel(rows, name, **match):
        """The selected row of `name` whose fields equal `match`, or None."""
        for r in rows:
            if r["dataset"] == name and r["selected"] and all(r[k] == v for k, v in match.items()):
                return r
        return None

    print(bold("━━ SUMMARY: selected models, VALIDATION error " + "━" * 30))
    print(f"   {'':30}" + "".join(f"{n:>10}" for n in datasets))
    lines = [("best achievable (Bayes)", [pct(BAYES_ERROR[n]) for n in datasets])]
    lines.append(("logistic regression", [pct(sel(log_cands, n, features="original")["val_error"]) for n in datasets]))
    lines.append(("logistic regression + ϕ", [pct(r["val_error"]) if (r := sel(log_cands, n, features=f"phi_{n}"))
                                              else "—" for n in datasets]))   # no feature map for linear
    lines.append(("network (mean of 3 seeds)", [pct(sel(net_configs, n)["val_error_mean"]) for n in datasets]))
    lines.append(("linear SVM", [pct(sel(svm_cands, n)["val_error"]) for n in datasets]))
    for label, values in lines:
        text = f"   {label:30}" + "".join(f"{v:>10}" for v in values)
        print(dim(text) if label.startswith("best") else text)
    # The summary is printed at the end of the run, but the selection happened earlier:
    # main.py freezes these choices before any model is evaluated on the test split.
    print(dim("   These choices were frozen before any model was evaluated on the test split; "
              "Experiment C below only evaluates them."))


def final_table(rows):
    """Experiment C: the selected models on train / validation / TEST (errors, not accuracies)."""
    def err(r, s):
        """Error on split `s` in %, followed by ±std when the row averages several seeds."""
        v, sd = r[f"{s}_error"], r[f"{s}_error_std"]
        return pct(v).strip() + (f"±{100 * sd:.1f}" if sd is not None else "")

    print()
    print(bold("━━ EXPERIMENT C: selected models, evaluated once on the TEST split " + "━" * 9))
    print(dim("   Values = classification errors. Network: mean ± std (ddof=1) over seeds 0, 1, 2. "
              "Time: training with diagnostics (SVM: libsvm fit, not comparable)."))
    print(f"\n   {'dataset':8} {'model':34} {'selected':16} {'train':>11} {'val':>11} {'test':>11} "
          f"{'test CE':>9} {'time s':>8}")
    last = None
    for r in rows:
        if last is not None and r["dataset"] != last:   # blank line between datasets
            print()
        last = r["dataset"]
        ce = "—" if r["test_ce"] is None else f"{r['test_ce']:.3f}"
        test = bold(f"{err(r, 'test'):>11}")
        print(f"   {r['dataset']:8} {r['model']:34} {r['hyperparameters']:16} {err(r, 'train'):>11} "
              f"{err(r, 'val'):>11} {test} {ce:>9} {r['train_time_s']:8.2f}")
    print(dim(f"\n   The same table is in {RESULTS_DIR.name}/final_table.md and {RESULTS_DIR.name}/final_table.csv"))
