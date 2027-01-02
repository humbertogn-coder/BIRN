"""CPU ledger: ``python benchmarks/recovery/budget.py LABEL -- command...``

Runs a command and appends its user + system CPU time (all child processes) to the ledger.
Refuses to start once the budget is spent.
"""

import json
import resource
import subprocess
import sys
from pathlib import Path

LEDGER = Path(__file__).resolve().parents[2] / "artifacts/recovery/self-repair-v1/cpu_ledger.json"
LIMIT_MIN = 60.0


def main():
    rows = json.loads(LEDGER.read_text()) if LEDGER.exists() else []
    used = sum(r["cpu_s"] for r in rows) / 60
    if len(sys.argv) < 3:
        print(json.dumps(rows, indent=1))
        raise SystemExit(f"used {used:.1f} of {LIMIT_MIN:.0f} CPU-min")
    if used >= LIMIT_MIN:
        raise SystemExit(f"budget spent: {used:.1f} CPU-min")
    i = sys.argv.index("--")
    rc = subprocess.run(sys.argv[i + 1 :]).returncode
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    rows = json.loads(LEDGER.read_text()) if LEDGER.exists() else []
    rows.append(
        {"label": " ".join(sys.argv[1:i]), "cpu_s": round(r.ru_utime + r.ru_stime, 1), "rc": rc}
    )
    LEDGER.write_text(json.dumps(rows, indent=1))
    print(f"[ledger] {rows[-1]} total {sum(q['cpu_s'] for q in rows) / 60:.1f} min")
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
