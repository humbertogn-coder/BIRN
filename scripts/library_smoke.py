"""Run the eight lessons against the installed package, from an empty folder outside the checkout.

    python scripts/library_smoke.py                 # any installation, editable included
    python scripts/library_smoke.py --installed     # also require a real installation (wheel)

Exit code 0 means that every lesson passed its own numerical checks.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CHECK = """
import birn
from birn import lab
print(birn.__version__, birn.__file__)
lab.load(r"{folder}/two_tanks.json"), lab.load(r"{folder}/exchange_pair.json")
"""


def main(installed: bool) -> int:
    # Strict legacy code page: a character that an old Windows console cannot print fails here.
    environment = os.environ | {"PYTHONIOENCODING": "cp1252:strict"}
    environment.pop("PYTHONPATH", None)
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch)
        for lesson in sorted((REPO / "examples" / "library").glob("0*.py")):
            shutil.copy(lesson, folder)
        for name in ("two_tanks", "exchange_pair"):
            shutil.copy(REPO / "src" / "birn" / "lab" / "examples" / f"{name}.json", folder)
        options = {"cwd": folder, "env": environment, "capture_output": True, "text": True}
        code = CHECK.format(folder=folder.as_posix())
        probe = subprocess.run([sys.executable, "-c", code], **options)
        if probe.returncode:
            print(probe.stderr)
            return 1
        version, _, location = probe.stdout.strip().partition(" ")
        print(f"birn {version} from {location}")
        if installed and Path(location).resolve().is_relative_to(REPO / "src"):
            print("This is the source checkout, not an installed wheel.")
            return 1
        failures = 0
        lessons = sorted(folder.glob("0*.py"))
        for lesson in lessons:
            start = time.perf_counter()
            command = [sys.executable, lesson.name, "--out", "results"]
            result = subprocess.run(command, **options)
            state = "ok" if result.returncode == 0 else "FAILED"
            print(f"{lesson.name:<20} {state}  {time.perf_counter() - start:5.1f} s")
            if result.returncode:
                failures += 1
                print(result.stderr)
        print(f"{len(lessons)} lessons, {failures} failed")
        return int(failures > 0 or len(lessons) != 8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--installed", action="store_true")
    raise SystemExit(main(parser.parse_args().installed))
