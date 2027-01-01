"""Run the frozen protocol ``library-pulse-v1`` and write every attempted row.

    python benchmarks/library/library_pulse_v1.py [--out artifacts/library/library-pulse-v1]

The protocol is ``configs/library/library_pulse_v1.json``. This is a check with a known answer,
not a benchmark of architectures. Takes a few seconds on one CPU core.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

from birn import lab  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs" / "library" / "library_pulse_v1.json"


def main(out: Path, overwrite: bool = False) -> lab.Comparison:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    start = time.perf_counter()
    data = lab.dataset("pulse_memory", seed=config["data"]["seed"])
    generation = time.perf_counter() - start
    if data.metadata["input_sha256"] != config["data"]["input_sha256"]:
        raise SystemExit("the generated inputs do not match the frozen hash")
    cases = {
        name: lab.Case(
            None if case["example"] is None else lab.example(case["example"]),
            method=case["method"],
            alpha=config["readout"]["alpha_grid"],
        )
        for name, case in config["cases"].items()
    }
    comparison = lab.compare(cases, data=data, metrics=config["metrics"])
    comparison.metadata["data_generation_s"] = generation
    comparison.metadata["protocol"] = config
    start = time.perf_counter()
    comparison.export(out, overwrite=overwrite)
    print(comparison.summary("validation"))
    print()
    print(comparison.summary("test"))
    print(f"\ndata generation {generation:.3f} s, export {time.perf_counter() - start:.3f} s")
    print(f"results in {out}")
    limit = config["checks"]["exact_reference_rmse_at_most"]
    exact = next(row for row in comparison.rows if row["case"] == "exact_reference")
    worst = max(v for k, v in exact["scores"]["test"].items() if k.endswith(" rmse"))
    if worst > limit:
        raise SystemExit(f"exact reference RMSE {worst:.1e} exceeds {limit:.0e}")
    return comparison


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    default = REPO / "artifacts" / "library" / "library-pulse-v1"
    parser.add_argument("--out", type=Path, default=default)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    main(args.out, args.overwrite)
