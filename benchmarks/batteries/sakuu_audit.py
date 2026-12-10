"""Audit of the Stanford/Sakuu lithium-metal cycling dataset (OSF 5DQWG).

Builds the canonical per-cycle table (docs/PROJECT_MASTER.md §6.3) from the raw MATLAB
files, cross-checks the two file types against each other and writes an audit report.
No raw or processed data are written inside Git-tracked paths.

Usage (repository root; ``--raw`` is the downloaded zip or the extracted folder)::

    python benchmarks/batteries/sakuu_audit.py --raw data/raw/sakuu/5dqwg-osfstorage-archive.zip

Outputs: ``data/processed/sakuu_cycles.csv`` (ignored by Git),
``artifacts/sakuu_audit/audit.json`` and ``artifacts/sakuu_audit/sakuu_audit.png``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import scipy.io as sio

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "artifacts" / "sakuu_audit"
DATASET_ID = "sakuu_osf_5dqwg"
ROLL = 20
COLUMNS = (
    "dataset_id",
    "cell_id",
    "protocol_id",
    "chemistry",
    "cycle_index",
    "elapsed_time_s",
    "charge_capacity_Ah",
    "discharge_capacity_Ah",
    "ce_fraction",
    "ce_lagged_fraction",
    f"ce_rolling{ROLL}_fraction",
    "temperature_K",
    "charge_rate_C",
    "discharge_rate_C",
    "charge_current_A",
    "discharge_current_A",
    "charge_end_current_A",
    "max_voltage_V",
    "min_voltage_V",
    "flag_formation",
    "flag_missing_capacity",
    "flag_ce_above_1",
)


def series(cycle, base: str) -> np.ndarray:
    """Read a per-sample field in SI base units (A, Ah) whatever unit suffix the file uses."""
    for unit, scale in (("mAh", 1e-3), ("Ah", 1.0), ("mA", 1e-3), ("A", 1.0)):
        name = f"{base}_{unit}"
        if name in cycle.dtype.names:
            return cycle[name][0, 0].ravel().astype(float) * scale
    return cycle[base][0, 0].ravel().astype(float)


def stat(values: np.ndarray, fn) -> float:
    return float(fn(values)) if values.size else float("nan")


def load_cell(cap_path: Path) -> dict:
    match = re.search(r"(G\d)-Cell(\d+)", cap_path.name)
    group, number = match.group(1), int(match.group(2))
    cell_id = f"{group}_Cell{number}"
    cap = sio.loadmat(cap_path)
    data_path = cap_path.with_name(f"{cell_id}_Data.mat")
    cycles = sio.loadmat(data_path)["data_cell"].ravel()
    in_mah = "chg_Capacity_mAh" in cycles[0].dtype.names
    unit = 1e-3 if in_mah else 1.0  # the summary file uses the same unit as the data file
    q_c = cap["cap_chg_per_cycle"].ravel() * unit
    q_d = cap["cap_dischg_per_cycle"].ravel() * unit
    n = len(q_c)
    if len(cycles) != n:
        raise ValueError(f"{cell_id}: {len(cycles)} cycles in data file, {n} in summary file")
    q_c_ts = np.array([stat(series(c, "chg_Capacity"), np.max) for c in cycles])
    q_d_ts = np.array([stat(series(c, "dischg_Capacity"), np.max) for c in cycles])
    i_c = np.array([stat(series(c, "chg_Current"), np.max) for c in cycles])
    i_c_end = np.array([stat(series(c, "chg_Current"), lambda v: v[-1]) for c in cycles])
    i_d = np.array([stat(np.abs(series(c, "dischg_Current")), np.median) for c in cycles])
    v_max = np.array([stat(series(c, "fullCycle_Voltage_V"), np.max) for c in cycles])
    v_min = np.array([stat(series(c, "fullCycle_Voltage_V"), np.min) for c in cycles])
    t_start = np.array([stat(series(c, "fullCycle_Time_s"), lambda v: v[0]) for c in cycles])
    t_end = np.array([stat(series(c, "fullCycle_Time_s"), lambda v: v[-1]) for c in cycles])
    dt = np.concatenate([np.diff(series(c, "dischg_Time_s")) for c in cycles[:50]])
    missing = ~(np.isfinite(q_c) & np.isfinite(q_d) & (q_c > 0))
    with np.errstate(invalid="ignore", divide="ignore"):
        ce = np.where(missing, np.nan, q_d / q_c)
        lagged = np.full(n, np.nan)
        lagged[:-1] = q_d[:-1] / q_c[1:]  # discharge n against the recharge that follows it
    rolling = np.full(n, np.nan)
    for i in range(ROLL - 1, n):  # causal window ending at cycle i; excludes formation
        window = slice(max(1, i - ROLL + 1), i + 1)
        if not missing[window].any() and i - ROLL + 1 >= 1:
            rolling[i] = q_d[window].sum() / q_c[window].sum()
    nominal = float(np.nanmedian(q_d[1:6]))
    return {
        "cell_id": cell_id,
        "group": group,
        "n_cycles": n,
        "nominal_capacity_Ah": nominal,
        "q_c": q_c,
        "q_d": q_d,
        "ce": ce,
        "ce_lagged": lagged,
        "ce_rolling": rolling,
        "elapsed": t_end - t_start[0],
        "t_start": t_start,
        "i_c": i_c,
        "i_d": i_d,
        "i_c_end": i_c_end,
        "v_max": v_max,
        "v_min": v_min,
        "missing": missing,
        "summary_vs_timeseries_max_abs_Ah": float(
            np.nanmax(np.abs(np.concatenate([q_c - q_c_ts, q_d - q_d_ts])))
        ),
        "discharge_sampling_s": float(np.median(dt)),
        "raw_capacity_unit": "mAh" if in_mah else "Ah",
    }


def dominant_period_hours(cell: dict) -> float:
    """Period (hours) of the strongest spectral peak of the per-cycle CE after detrending."""
    ok = ~cell["missing"]
    ok[0] = False
    ce = cell["ce"][ok]
    ce = ce[np.abs(ce - np.median(ce)) < 0.05][:256]
    if ce.size < 64:
        return float("nan")
    x = ce - np.convolve(ce, np.ones(15) / 15, mode="same")
    spectrum = np.abs(np.fft.rfft(x[8:-8] * np.hanning(x.size - 16)))
    freqs = np.fft.rfftfreq(x.size - 16)
    peak = freqs[1 + np.argmax(spectrum[1:])]
    cycle_hours = float(np.median(np.diff(cell["t_start"]))) / 3600.0
    return cycle_hours / peak


def cell_summary(cell: dict) -> dict:
    ok = ~cell["missing"]
    ok[0] = False  # formation cycle reported separately
    ce, lag, roll = cell["ce"][ok], cell["ce_lagged"][ok], cell["ce_rolling"]
    roll = roll[np.isfinite(roll)]
    lag = lag[np.isfinite(lag)]
    ineff = 1.0 - np.median(roll)
    return {
        "cell_id": cell["cell_id"],
        "group": cell["group"],
        "n_cycles": cell["n_cycles"],
        "n_missing_capacity": int(cell["missing"].sum()),
        "nominal_capacity_Ah": cell["nominal_capacity_Ah"],
        "charge_rate_C": float(np.nanmedian(cell["i_c"]) / cell["nominal_capacity_Ah"]),
        "discharge_rate_C": float(np.nanmedian(cell["i_d"]) / cell["nominal_capacity_Ah"]),
        "voltage_window_V": [float(np.nanmin(cell["v_min"])), float(np.nanmax(cell["v_max"]))],
        "test_days": float(np.nanmax(cell["elapsed"]) / 86400.0),
        "cycle_hours": float(np.median(np.diff(cell["t_start"])) / 3600.0),
        "capacity_retention_last": float(cell["q_d"][ok][-1] / cell["nominal_capacity_Ah"]),
        "formation_ce_percent": float(100 * cell["ce"][0]),
        "ce_median_percent": float(100 * np.median(ce)),
        "ce_sd_pp": float(100 * np.std(ce)),
        "ce_robust_sd_pp": float(100 * 1.4826 * np.median(np.abs(ce - np.median(ce)))),
        "fraction_ce_above_100": float(np.mean(ce > 1.0)),
        "ce_lagged_median_percent": float(100 * np.median(lag)),
        "ce_lagged_robust_sd_pp": float(100 * 1.4826 * np.median(np.abs(lag - np.median(lag)))),
        f"ce_rolling{ROLL}_median_percent": float(100 * np.median(roll)),
        f"ce_rolling{ROLL}_robust_sd_pp": float(
            100 * 1.4826 * np.median(np.abs(roll - np.median(roll)))
        ),
        "median_inefficiency_pp": float(100 * ineff),
        "per_cycle_noise_over_inefficiency": float(
            1.4826 * np.median(np.abs(ce - np.median(ce))) / abs(ineff)
        ),
        "ce_fluctuation_period_hours": dominant_period_hours(cell),
        "summary_vs_timeseries_max_abs_Ah": cell["summary_vs_timeseries_max_abs_Ah"],
        "discharge_sampling_s": cell["discharge_sampling_s"],
        "raw_capacity_unit": cell["raw_capacity_unit"],
    }


def write_table(cells: list[dict], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    with path.open("w") as handle:
        handle.write(",".join(COLUMNS) + "\n")
        for cell in cells:
            cap = cell["nominal_capacity_Ah"]
            for i in range(cell["n_cycles"]):
                values = (
                    DATASET_ID,
                    cell["cell_id"],
                    cell["group"],
                    "Li-metal|NMC811",
                    i + 1,
                    cell["elapsed"][i],
                    cell["q_c"][i],
                    cell["q_d"][i],
                    cell["ce"][i],
                    cell["ce_lagged"][i],
                    cell["ce_rolling"][i],
                    float("nan"),
                    cell["i_c"][i] / cap,
                    cell["i_d"][i] / cap,
                    cell["i_c"][i],
                    cell["i_d"][i],
                    cell["i_c_end"][i],
                    cell["v_max"][i],
                    cell["v_min"][i],
                    int(i == 0),
                    int(cell["missing"][i]),
                    int(bool(cell["ce"][i] > 1.0)),
                )
                handle.write(
                    ",".join(f"{v:.8g}" if isinstance(v, float) else str(v) for v in values) + "\n"
                )
                rows += 1
    return rows


GROUP_COLORS = {"G1": "#257de0", "G2": "#f47230", "G3": "#00b894", "G4": "#f2a600"}


def make_figure(cells: list[dict], summaries: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def style(ax, title):
        ax.set_title(title, loc="left", fontsize=10, color="#191919")
        ax.grid(True, color="#e6e6e6")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors="#666666", labelsize=8)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), dpi=150)
    ax = axes[0, 0]
    for cell in cells:
        ok = ~cell["missing"]
        x = np.arange(1, cell["n_cycles"] + 1)[ok]
        ax.plot(
            x,
            cell["q_d"][ok] / cell["nominal_capacity_Ah"],
            color=GROUP_COLORS[cell["group"]],
            lw=1,
            alpha=0.8,
        )
    for group, color in GROUP_COLORS.items():
        n = sum(c["group"] == group for c in cells)
        ax.plot([], [], color=color, lw=2, label=f"{group} ({n} cells)")
    ax.set_ylim(0.5, 1.12)
    ax.set_xlabel("cycle")
    ax.set_ylabel("discharge capacity / initial")
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    style(ax, "(a) Capacity retention, 23 cells")

    example = next(c for c in cells if c["cell_id"] == "G4_Cell1")
    ax = axes[0, 1]
    x = np.arange(1, example["n_cycles"] + 1)
    ax.plot(
        x[1:], 100 * example["ce"][1:], ".", color="#9ec5f0", ms=4, label="per-cycle CE = Qd / Qc"
    )
    ax.plot(
        x,
        100 * example["ce_rolling"],
        color="#257de0",
        lw=2,
        label=f"cumulative CE over {ROLL} cycles",
    )
    ax.axhline(100, color="#666666", lw=1, ls="--")
    ax.set_ylim(98, 102)
    ax.set_xlabel("cycle")
    ax.set_ylabel("coulombic efficiency (%)")
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    style(ax, "(b) Per-cycle CE is noise-dominated (cell G4_Cell1)")

    ax = axes[1, 0]
    hours = (example["t_start"][1:201] - example["t_start"][1]) / 3600.0
    ax.plot(hours / 24.0, 100 * example["ce"][1:201], "-o", color="#257de0", ms=3, lw=1)
    for day in range(int(hours[-1] / 24) + 1):
        ax.axvline(day, color="#e6e6e6", lw=0.8)
    ax.set_ylim(98, 102)
    ax.set_xlabel("days since first regular cycle (grid = 24 h)")
    ax.set_ylabel("per-cycle CE (%)")
    period = next(s for s in summaries if s["cell_id"] == "G4_Cell1")["ce_fluctuation_period_hours"]
    style(ax, f"(c) The fluctuation is periodic: ≈ {period:.0f} h (cell G4_Cell1)")

    ax = axes[1, 1]
    for cell in cells:
        ax.plot(
            np.arange(1, cell["n_cycles"] + 1),
            100 * (1 - cell["ce_rolling"]),
            color=GROUP_COLORS[cell["group"]],
            lw=1,
            alpha=0.8,
        )
    ax.axhline(0, color="#666666", lw=1, ls="--")
    ax.set_ylim(-0.3, 1.5)
    ax.set_xlabel("cycle")
    ax.set_ylabel(f"inefficiency 100 (1 - CE), {ROLL}-cycle cumulative (pp)")
    style(ax, "(d) Smoothed inefficiency, 23 cells (colors as in a; axis clipped at 1.5)")
    fig.suptitle(
        "Stanford/Sakuu Li-metal dataset (OSF 5DQWG): cycle-accounting audit",
        x=0.01,
        ha="left",
        fontsize=11,
        color="#191919",
    )
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True, help="downloaded zip or extracted folder")
    parser.add_argument("--table", default=str(REPO / "data" / "processed" / "sakuu_cycles.csv"))
    args = parser.parse_args()
    raw = Path(args.raw)
    provenance = {
        "source_url": "https://osf.io/5dqwg/",
        "doi": "10.17605/OSF.IO/5DQWG",
        "license": "NOT VERIFIED (no licence file in the archive; check the OSF page)",
    }
    with tempfile.TemporaryDirectory() as tmp:
        if raw.is_file():
            provenance["archive_name"] = raw.name
            provenance["archive_sha256"] = hashlib.sha256(raw.read_bytes()).hexdigest()
            with zipfile.ZipFile(raw) as archive:
                provenance["archive_files"] = len(archive.namelist())
                archive.extractall(tmp)
            raw = Path(tmp)
        paths = sorted(raw.glob("Group */*_capacity_degradation.mat"))
        cells = [load_cell(p) for p in paths]
    summaries = [cell_summary(c) for c in cells]
    rows = write_table(cells, Path(args.table))
    OUT.mkdir(parents=True, exist_ok=True)

    def pooled(key):
        values = np.array([s[key] for s in summaries], dtype=float)
        return {
            "median": float(np.nanmedian(values)),
            "min": float(np.nanmin(values)),
            "max": float(np.nanmax(values)),
        }

    groups = {}
    for g in sorted({s["group"] for s in summaries}):
        members = [s for s in summaries if s["group"] == g]
        groups[g] = {
            "n_cells": len(members),
            "nominal_capacity_Ah": float(np.median([m["nominal_capacity_Ah"] for m in members])),
            "charge_rates_C": sorted({round(m["charge_rate_C"], 2) for m in members}),
            "discharge_rate_C": float(np.median([m["discharge_rate_C"] for m in members])),
            "cycles": [min(m["n_cycles"] for m in members), max(m["n_cycles"] for m in members)],
            "retention_last": [
                round(min(m["capacity_retention_last"] for m in members), 2),
                round(max(m["capacity_retention_last"] for m in members), 2),
            ],
        }
    audit = {
        "dataset_id": DATASET_ID,
        "provenance": provenance,
        "n_cells": len(cells),
        "n_cycle_rows": rows,
        "groups": groups,
        "pooled": {
            key: pooled(key)
            for key in (
                "ce_median_percent",
                "ce_robust_sd_pp",
                "fraction_ce_above_100",
                "ce_lagged_robust_sd_pp",
                f"ce_rolling{ROLL}_robust_sd_pp",
                "median_inefficiency_pp",
                "per_cycle_noise_over_inefficiency",
                "ce_fluctuation_period_hours",
                "summary_vs_timeseries_max_abs_Ah",
                "discharge_sampling_s",
            )
        },
        "cells": summaries,
    }
    (OUT / "audit.json").write_text(json.dumps(audit, indent=1) + "\n")
    make_figure(cells, summaries, OUT / "sakuu_audit.png")
    print(
        json.dumps(
            {"n_cells": len(cells), "rows": rows, "groups": groups, "pooled": audit["pooled"]},
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
