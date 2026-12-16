# ruff: noqa  (exploratory development script, kept as run; see README.md)
"""Shared helpers for forecast-v2 development (scratch)."""
import importlib.util, os, sys, time, pickle
from pathlib import Path
import numpy as np
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
def _load(name, f):
    s = importlib.util.spec_from_file_location(name, ROOT / "benchmarks/forecast" / f)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
run = _load("fc_run_dev", "run.py")
from birn.forecast import data as D, fleet as F, baselines as B  # noqa
CFG = run.load_cfg(ROOT / "configs/forecast/forecast_v2.json")
run.CFG = CFG
DEV_SPLITS = ("train", "val", "test_id", "test_ood")  # never test2_*

def concat(a, b):
    return {k: np.concatenate([a[k], b[k]]) for k in a if k in b}

def load_data(n_train=None):
    d = run.Data(CFG, splits=DEV_SPLITS, n_train=n_train)
    d.batches["dev"] = concat(d.batches["val"], d.batches["test_id"])
    d.batches["dev_ood"] = d.batches["test_ood"]
    return d

def rmse(q, b):
    return D.forecast_errors(q, b["q_true"])["rmse"]

OUT = ROOT / "artifacts/forecast/forecast-v2/dev"
OUT.mkdir(parents=True, exist_ok=True)
def save(name, obj):
    with open(OUT / f"{name}.pkl", "wb") as f:
        pickle.dump(obj, f)
def load(name):
    with open(OUT / f"{name}.pkl", "rb") as f:
        return pickle.load(f)
