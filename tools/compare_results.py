"""Check that a run, on this or another machine, reproduces the submitted results.

    python main.py                           # writes a new run to current_results/
    python tools/compare_results.py check    # compares current_results/ with results_reference/
    python tools/compare_results.py save     # makes the current run the new reference (on purpose only)

results_reference/ holds the submitted results, the ones used in the report. main.py never
writes there, so running it cannot overwrite them; only `save` replaces them.
Timing columns and environment.json are ignored (they always differ between machines).
Numbers are compared with a small tolerance (1e-6, absolute plus relative), because a
different CPU or linear-algebra library can change the last decimal digits.
Exit code 0 if everything matches, 1 otherwise. Figures are not compared: look at them.
"""
import csv
import json
import shutil
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):   # never crash on a character the console cannot show
    sys.stdout.reconfigure(errors="replace")

ROOT = Path(__file__).resolve().parent.parent
# the same folders as RESULTS_DIR and REFERENCE_DIR in src/config.py
NEW, REF = ROOT / "current_results", ROOT / "results_reference"
TOL = 1e-6
SKIP = {"environment.json", "parameter_snapshots.json"}   # machine-specific / dashboard only
KEY_FILES = ("selection.json", "final_table.csv")     # the model choices and the final numbers


def as_number(x):
    """x as a float if it is (or is a string holding) a number, otherwise None.
    Booleans are not numbers here, so True/False are compared as text."""
    if isinstance(x, bool) or x is None:
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def compare(a, b, path, diffs, worst):
    """Recursively compare `a` (new) with `b` (reference).

    Appends a human-readable line to `diffs` for every difference beyond the tolerance
    and keeps the largest numeric gap seen in worst[0]. Keys containing "time" are skipped.
    """
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            diffs.append(f"{path}: different keys {sorted(set(a) ^ set(b))}")
        for k in set(a) & set(b):
            if "time" in str(k):
                continue
            compare(a[k], b[k], f"{path}.{k}", diffs, worst)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append(f"{path}: length {len(a)} instead of {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, f"{path}[{i}]", diffs, worst)
    else:
        x, y = as_number(a), as_number(b)
        if x is not None and y is not None:
            gap = abs(x - y)
            worst[0] = max(worst[0], gap)
            if gap > TOL + TOL * abs(y):
                diffs.append(f"{path}: {a} instead of {b}")
        elif a != b:
            diffs.append(f"{path}: {a!r} instead of {b!r}")


def load(path):
    """Read a results file: JSON as Python objects, CSV as a list of dicts (all values are strings)."""
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    if path.suffix == ".csv":
        with open(path, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    return path.read_text(encoding="utf-8")


def check():
    """Compare every CSV/JSON file of results_reference/ with the one in current_results/ and print a report."""
    if not REF.exists():
        print(f"{REF.name}/ is missing: it holds the submitted results. To make the current run the "
              f"reference, run 'python tools/compare_results.py save'.")
        return 1
    if not NEW.exists():
        print(f"{NEW.name}/ not found: run 'python main.py' first, then this check.")
        return 1
    files = sorted(p.name for p in REF.iterdir() if p.is_file() and p.name not in SKIP and p.suffix in (".csv", ".json"))
    all_ok = True
    print(f"Comparing {NEW.name}/ (latest run) with {REF.name}/ (submitted results), timings excluded:\n")
    for name in files:
        if not (NEW / name).exists():
            print(f"  MISSING    {name}")
            all_ok = False
            continue
        diffs, worst = [], [0.0]
        compare(load(NEW / name), load(REF / name), name, diffs, worst)
        if diffs:
            all_ok = False
            print(f"  DIFFERENT  {name}  ({len(diffs)} differences)")
            for d in diffs[:5]:   # the first few are enough to see what is going on
                print(f"               {d}")
        elif worst[0] == 0:
            print(f"  identical  {name}")
        else:
            print(f"  equal      {name}  (largest difference {worst[0]:.1e}, last digits only)")
    print()
    key_ok = all((NEW / k).exists() and not _diff(k) for k in KEY_FILES)
    print("Model choices and final table:", "SAME as the reference" if key_ok else "DIFFERENT from the reference")
    print("Overall result:", "OK, results reproduced" if all_ok else "there are differences (see above)")
    figures = sorted(p.name for p in (NEW / "figures").glob("*.png")) if (NEW / "figures").exists() else []
    print(f"Figures to check by eye in {NEW.name}/figures/ (submitted ones in {REF.name}/figures/): "
          f"{', '.join(figures) or 'none found'}")
    return 0 if all_ok else 1


def _diff(name):
    """List of differences between the new and the reference copy of one file."""
    diffs = []
    compare(load(NEW / name), load(REF / name), name, diffs, [0.0])
    return diffs


def save():
    """Replace results_reference/ with a copy of current_results/ (the current run becomes
    the reference). parameter_snapshots.json is left out: it only feeds the dashboard."""
    if not NEW.exists():
        print(f"{NEW.name}/ not found: run 'python main.py' first.")
        return 1
    if REF.exists():
        shutil.rmtree(REF)
    shutil.copytree(NEW, REF, ignore=shutil.ignore_patterns("parameter_snapshots.json"))
    print(f"Copied {NEW.name}/ to {REF.name}/: the current run is now the reference.")
    return 0


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command not in ("save", "check"):
        print(__doc__)
        sys.exit(2)
    sys.exit(save() if command == "save" else check())
