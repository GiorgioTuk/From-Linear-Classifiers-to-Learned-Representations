"""Readable console output: a progress bar while training and a per-dataset summary.

Only presentation: nothing here changes a result. Colours and animations are used only
when the output is a terminal that understands ANSI escape codes (Linux, macOS, Windows
Terminal, VS Code; on the old Windows console they are switched on if possible). In any
other case, e.g. output redirected to a file, plain text is printed instead.
The short notes next to each model are reading aids, not results for the report.
"""
import math
import os
import sys
import time

from .config import BAYES_ERROR, SPLIT_SIZES

LN2 = math.log(2.0)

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


_TTY = _ansi_terminal()


def _style(code):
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
    return f"{100 * x:5.1f}%"


# ------------------------------------------------------------------------ progress
class Progress:
    """One bar for the whole pipeline, redrawn in place: [#####-----] 34/60  label."""

    def __init__(self, total, width=28):
        self.total, self.width, self.done = total, width, 0
        self.start_time = time.perf_counter()

    def _draw(self, label):
        if not _TTY:
            return
        filled = int(self.width * self.done / self.total)
        bar = "█" * filled + "░" * (self.width - filled)
        elapsed = time.perf_counter() - self.start_time
        head = f"  {bar} {self.done:3d}/{self.total}  {elapsed:5.1f}s  "
        _redraw(f"  {cyan(bar)} {self.done:3d}/{self.total}  {elapsed:5.1f}s  {_fit(label, len(head))}")

    def start(self, label):
        self._draw(label)

    def finish(self):
        self.done += 1

    def close(self):
        self._draw("fatto")
        if _TTY:
            sys.stdout.write("\n\n")
        return time.perf_counter() - self.start_time


# ------------------------------------------------------------------------ status
class Status:
    """`with Status("label"):` shows an animated spinner and the elapsed time while a
    slow step runs, then leaves a "✓ label (x.x s)" line. Plain text when not a terminal."""

    FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

    def __init__(self, label):
        self.label = label

    def _spin(self):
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
        return False


# ------------------------------------------------------------------------ summary
def _near_floor(name, error):
    """True when an error is within ~2 standard errors of the Bayes error on validation."""
    b = BAYES_ERROR[name]
    return error <= b + 2 * math.sqrt(max(b * (1 - b), 0.0) / SPLIT_SIZES["val"]) + 1e-12


def _tie_note(rows, chosen, count_key, rule):
    others = [r for r in rows if r is not chosen and r.get(count_key) == chosen.get(count_key)]
    return dim(f"pareggio con {len(others)} → {rule}") if others else ""


def _row(selected, label, columns, note=""):
    """One aligned table row; the selected one is starred and green."""
    text = f" {'★' if selected else ' '} {label:<40}" + "".join(columns)
    print((green(text) if selected else text) + (f"  {note}" if note else ""))


def _header(title, columns):
    print("\n   " + bold(f"{title:<40}") + "".join(columns))


def dataset_summary(name, log_cands, net_configs, svm_cands):
    floor = BAYES_ERROR[name]
    print(bold(f"━━ {name.upper()} " + "━" * (72 - len(name))))
    print(dim(f"   minimo possibile (errore di Bayes) {pct(floor).strip()}   ·   "
              f"una CE di {LN2:.3f} = ln 2 vuol dire 'probabilità 1/2 per tutti'"))

    # logistic, one block per feature set
    for features in dict.fromkeys(c["features"] for c in log_cands if c["dataset"] == name):
        rows = [c for c in log_cands if c["dataset"] == name and c["features"] == features]
        title = "LOGISTICA" if features == "original" else f"LOGISTICA + feature {features}"
        _header(title, [f"{'train err':>10}", f"{'val err':>9}", f"{'val CE':>8}"])
        chosen = next(r for r in rows if r["selected"])
        for r in rows:
            _row(r["selected"], f"λ={r['lam']:g}",
                 [f"{pct(r['train_error']):>10}", f"{pct(r['val_error']):>9}", f"{r['val_ce']:8.3f}"],
                 _tie_note(rows, chosen, "val_errors_count", "vince il λ più grande") if r["selected"] else "")
        if abs(chosen["val_ce"] - LN2) < 5e-3:
            print(yellow("     → CE ≈ ln 2: la regola non impara niente (limite della classe affine)"))
        elif _near_floor(name, chosen["val_error"]):
            print(green("     → al minimo possibile" + (": l'errore che resta è il rumore delle etichette"
                                                       if BAYES_ERROR[name] > 0 else " (dati separabili, nessun rumore)")))

    # network
    rows = [c for c in net_configs if c["dataset"] == name]
    _header("RETE ReLU (media ± dev. std sui 3 seed)",
            [f"{'train err':>10}", f"{'val err':>13}", f"{'val CE':>8}", "   val err per seed"])
    chosen = next(r for r in rows if r["selected"])
    for r in rows:
        per_seed = "  ".join(pct(float(v)).strip() for v in r["val_error_per_seed"].split())
        _row(r["selected"], f"h={r['h']}, λ={r['lam']:g}",
             [f"{pct(r['train_error_mean']):>10}",
              f"{pct(r['val_error_mean']) + '±' + format(100 * r['val_error_std_ddof1'], '.1f'):>13}",
              f"{r['val_ce_mean']:8.3f}", f"   {per_seed}"],
             _tie_note(rows, chosen, "val_errors_count_total", "vince h più piccolo, poi λ più grande")
             if r["selected"] else "")
    for r in rows:
        seeds = [float(v) for v in r["val_error_per_seed"].split()]
        if max(seeds) - min(seeds) > 0.05:
            print(yellow(f"     → h={r['h']}, λ={r['lam']:g}: i seed danno risultati molto diversi "
                         f"({pct(min(seeds)).strip()}–{pct(max(seeds)).strip()}): conta l'ottimizzazione"))
    if _near_floor(name, chosen["val_error_mean"]):
        print(green("     → la rete scelta è al minimo possibile"))

    # svm
    rows = [c for c in svm_cands if c["dataset"] == name]
    _header("SVM LINEARE (sklearn SVC)", [f"{'train err':>10}", f"{'val err':>9}", f"{'|w|':>8}", f"{'#SV':>7}"])
    chosen = next(r for r in rows if r["selected"])
    for r in rows:
        _row(r["selected"], f"C={r['C']:g}",
             [f"{pct(r['train_error']):>10}", f"{pct(r['val_error']):>9}", f"{r['w_norm']:8.3f}",
              f"{r['n_support_vectors']:7d}"],
             _tie_note(rows, chosen, "val_errors_count", "vince il C più piccolo") if r["selected"] else "")
    if chosen["constant_on_train"]:
        print(yellow("     → w ≈ 0: classificatore costante, nessuna frontiera da disegnare"))
    elif chosen["val_error"] > 0.4:
        print(yellow("     → una retta non basta: stesso fallimento della logistica (limite della classe)"))
    print()


def overview(log_cands, net_configs, svm_cands, datasets):
    """One table with the selected model of every family, on validation only."""
    def sel(rows, name, **match):
        for r in rows:
            if r["dataset"] == name and r["selected"] and all(r[k] == v for k, v in match.items()):
                return r
        return None

    print(bold("━━ RIEPILOGO: modelli scelti, errore di VALIDATION " + "━" * 25))
    print(f"   {'':26}" + "".join(f"{n:>10}" for n in datasets))
    lines = [("minimo possibile (Bayes)", [pct(BAYES_ERROR[n]) for n in datasets])]
    lines.append(("logistica", [pct(sel(log_cands, n, features="original")["val_error"]) for n in datasets]))
    lines.append(("logistica + feature φ", [pct(r["val_error"]) if (r := sel(log_cands, n, features=f"phi_{n}"))
                                            else "—" for n in datasets]))
    lines.append(("rete (media 3 seed)", [pct(sel(net_configs, n)["val_error_mean"]) for n in datasets]))
    lines.append(("SVM lineare", [pct(sel(svm_cands, n)["val_error"]) for n in datasets]))
    for label, values in lines:
        text = f"   {label:26}" + "".join(f"{v:>10}" for v in values)
        print(dim(text) if label.startswith("minimo") else text)
    print(dim("   Queste scelte sono congelate qui, prima di calcolare qualsiasi numero sul test."))


def final_table(rows):
    """Experiment C: the selected models on train / validation / TEST (errors, not accuracies)."""
    def err(r, s):
        v, sd = r[f"{s}_error"], r[f"{s}_error_std"]
        return pct(v).strip() + (f"±{100 * sd:.1f}" if sd is not None else "")

    print()
    print(bold("━━ ESPERIMENTO C: modelli scelti, valutati una sola volta sul TEST " + "━" * 9))
    print(dim("   Valori = errori di classificazione. Rete: media ± dev. std (ddof=1) sui seed 0, 1, 2. "
              "Tempo: training con diagnostica (SVM: fit di libsvm, non confrontabile)."))
    print(f"\n   {'dataset':8} {'modello':34} {'scelta':16} {'train':>11} {'val':>11} {'test':>11} "
          f"{'test CE':>9} {'tempo s':>8}")
    last = None
    for r in rows:
        if last is not None and r["dataset"] != last:
            print()
        last = r["dataset"]
        ce = "—" if r["test_ce"] is None else f"{r['test_ce']:.3f}"
        test = bold(f"{err(r, 'test'):>11}")
        print(f"   {r['dataset']:8} {r['model']:34} {r['hyperparameters']:16} {err(r, 'train'):>11} "
              f"{err(r, 'val'):>11} {test} {ce:>9} {r['train_time_s']:8.2f}")
    print(dim(f"\n   Tabella anche in results/final_table.md e results/final_table.csv"))
