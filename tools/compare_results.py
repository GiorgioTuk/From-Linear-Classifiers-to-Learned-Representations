"""Check that a run on another machine reproduces the reference results.

    python tools/compare_results.py save     # BEFORE running main.py: copy results/ to results_reference/
    python main.py                           # recompute everything
    python tools/compare_results.py check    # compare the new results/ with the copy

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

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

ROOT = Path(__file__).resolve().parent.parent
NEW, REF = ROOT / "results", ROOT / "results_reference"
TOL = 1e-6
SKIP = {"environment.json", "parameter_snapshots.json"}
KEY_FILES = ("selection.json", "final_table.csv")     # the model choices and the final numbers


def as_number(x):
    if isinstance(x, bool) or x is None:
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def compare(a, b, path, diffs, worst):
    """Recursive comparison; appends human-readable differences, tracks the largest numeric gap."""
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            diffs.append(f"{path}: chiavi diverse {sorted(set(a) ^ set(b))}")
        for k in set(a) & set(b):
            if "time" in str(k):
                continue
            compare(a[k], b[k], f"{path}.{k}", diffs, worst)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append(f"{path}: lunghezza {len(a)} invece di {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, f"{path}[{i}]", diffs, worst)
    else:
        x, y = as_number(a), as_number(b)
        if x is not None and y is not None:
            gap = abs(x - y)
            worst[0] = max(worst[0], gap)
            if gap > TOL + TOL * abs(y):
                diffs.append(f"{path}: {a} invece di {b}")
        elif a != b:
            diffs.append(f"{path}: {a!r} invece di {b!r}")


def load(path):
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    if path.suffix == ".csv":
        with open(path, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    return path.read_text(encoding="utf-8")


def check():
    if not REF.exists():
        print("Manca results_reference/: esegui prima 'python tools/compare_results.py save', poi 'python main.py'.")
        return 1
    files = sorted(p.name for p in REF.iterdir() if p.is_file() and p.name not in SKIP and p.suffix in (".csv", ".json"))
    all_ok = True
    print(f"Confronto di {NEW.name}/ (appena calcolati) con {REF.name}/ (riferimento), tempi esclusi:\n")
    for name in files:
        if not (NEW / name).exists():
            print(f"  MANCA      {name}")
            all_ok = False
            continue
        diffs, worst = [], [0.0]
        compare(load(NEW / name), load(REF / name), name, diffs, worst)
        if diffs:
            all_ok = False
            print(f"  DIVERSO    {name}  ({len(diffs)} differenze)")
            for d in diffs[:5]:
                print(f"               {d}")
        elif worst[0] == 0:
            print(f"  identico   {name}")
        else:
            print(f"  uguale     {name}  (differenza massima {worst[0]:.1e}, solo ultime cifre)")
    print()
    key_ok = all((NEW / k).exists() and not _diff(k) for k in KEY_FILES)
    print("Scelte dei modelli e tabella finale:", "UGUALI al riferimento" if key_ok else "DIVERSE dal riferimento")
    print("Esito complessivo:", "OK, risultati riprodotti" if all_ok else "ci sono differenze (vedi sopra)")
    figures = sorted(p.name for p in (NEW / "figures").glob("*.png")) if (NEW / "figures").exists() else []
    print(f"Figure da controllare a occhio in results/figures/: {', '.join(figures) or 'nessuna trovata'}")
    return 0 if all_ok else 1


def _diff(name):
    diffs = []
    compare(load(NEW / name), load(REF / name), name, diffs, [0.0])
    return diffs


def save():
    if not NEW.exists():
        print("Non trovo results/: niente da salvare.")
        return 1
    if REF.exists():
        shutil.rmtree(REF)
    shutil.copytree(NEW, REF)
    print(f"Copiato {NEW.name}/ in {REF.name}/. Ora esegui 'python main.py', poi "
          f"'python tools/compare_results.py check'.")
    return 0


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command not in ("save", "check"):
        print(__doc__)
        sys.exit(2)
    sys.exit(save() if command == "save" else check())
