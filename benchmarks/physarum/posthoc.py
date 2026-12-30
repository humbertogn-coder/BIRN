"""Post hoc checks of physarum-v1 (NOT registered; docs/PHYSARUM_RESULTS.md, section 4).

1. ``P2_linear`` retrained at learning rate 0.03 (the registered 0.1 lost one seed).
2. Association at delay 5 with the 15 blank lead-in steps used in training.
3. Error by query position (does reading disturb the memory?), and with the state restored to
   its pre-query value before every query.
4. Peak process memory per model.
"""

from __future__ import annotations

import json
import pickle
import subprocess
import sys

import common as C
import jax
import jax.numpy as jnp
import numpy as np
import run as RUN
import summary as S

from birn.physarum import network as N
from birn.physarum import tasks as T

NAMES = ("P2_x", "P2_linear_lr03", "P2_small_world", "gru_params", "hebbian", "fast_weights", "fwp")


def protected_queries(model, params, u, cut):
    """Every query starts from the state at the end of the delay."""

    def one(a):
        s, _ = N.rollout(model, params, a[:cut])
        return jax.vmap(lambda q: N.rollout(model, params, q[None], s)[1][1][0])(a[cut:])

    return jax.jit(jax.vmap(one))(u)


def train_lr03():
    out = C.ART / "posthoc"
    out.mkdir(exist_ok=True)
    for s in S.SEEDS:
        for t in C.TASKS:
            path = out / f"{t}__P2_linear_lr03__s{s}.npz"
            if path.exists():
                continue
            p, info = C.train(t, "P2_linear", seed=s, lr=3e-2, steps=C.STEPS)
            res = RUN.evaluate(t, "P2_linear", p)
            meta = {k: info[k] for k in ("val", "compile_s", "train_s")}
            np.savez_compressed(path, meta=json.dumps(meta), **res)
            path.with_suffix(".pkl").write_bytes(
                pickle.dumps(jax.tree_util.tree_map(np.asarray, p))
            )
            print(path.stem, round(info["val"], 3), flush=True)


def params_of(name, task, s):
    d = "posthoc" if name.endswith("lr03") else "final"
    p = pickle.loads((C.ART / d / f"{task}__{name}__s{s}.pkl").read_bytes())
    return C.make(name.replace("_lr03", ""), task), jax.tree_util.tree_map(jnp.asarray, p)


def main():
    train_lr03()
    runs, extra, out = S.load(), S.load("posthoc"), {}
    allr = runs | extra
    f20 = lambda r: S.assoc_err(r, [20])  # noqa: E731
    for m in ("P2_x", "P2_linear_lr03"):
        for b in RUN.CFG["matched_controls"]:
            out[f"assoc20_{m}_vs_{b}"] = S.compare(
                S.stack(allr, "assoc", m, f20), S.stack(allr, "assoc", b, f20)
            )
            out[f"switch_{m}_vs_{b}"] = S.compare(
                S.stack(allr, "switch", m, S.switch_err),
                S.stack(allr, "switch", b, S.switch_err),
                True,
            )
        out[f"switch_{m}_vs_P0_extra_states"] = S.compare(
            S.stack(allr, "switch", m, S.switch_err),
            S.stack(allr, "switch", "P0_extra_states", S.switch_err),
            True,
        )
        out[f"assoc20_{m}_vs_P0_extra_states"] = S.compare(
            S.stack(allr, "assoc", m, f20), S.stack(allr, "assoc", "P0_extra_states", f20)
        )
        out[f"retained20_{m}"] = [S.retained(allr["assoc", m, s], 20)[1] for s in S.SEEDS]
        out[f"frozen_{m}"] = [
            float(((r["frozen_pred"] - r["frozen_y"]) ** 2).mean())
            for r in (allr["assoc", m, s] for s in S.SEEDS)
        ]
        for d in (50, 100):
            out[f"H3_{m}_{d}"] = S.compare(
                *(
                    S.stack(allr, "assoc", q, lambda r, d=d: S.assoc_err(r, [d]))
                    for q in (m, "P0_extra_states")
                )
            )
    rng = np.random.default_rng([RUN.CFG["test_seed"], 9])
    u5, y5 = T.association(rng, C.TEST_KEYS, 2048, delay=5, pad=15)
    u20, y20 = T.association(rng, C.TEST_KEYS, 2048, delay=20)
    out["padded5"], out["by_position"], out["protected"] = {}, {}, {}
    for m in NAMES:
        a, pos, pro = [], [], []
        for s in S.SEEDS:
            model, p = params_of(m, "assoc", s)
            a.append(float(((np.asarray(N.apply_model(model, p, u5))[:, -4:] - y5) ** 2).mean()))
            q = np.asarray(N.apply_model(model, p, u20))[:, -4:]
            pos.append(((q - y20) ** 2).mean(0))
            pro.append(((np.asarray(protected_queries(model, p, u20, 24)) - y20) ** 2).mean(0))
        out["padded5"][m] = a
        out["by_position"][m] = np.mean(pos, 0).tolist()
        out["protected"][m] = np.mean(pro, 0).tolist()
    u, y, *_ = T.switching(rng, 4096)
    vu, vy, *_ = T.switching(np.random.default_rng(5), 1000)
    ff = min(
        (0.4, 0.5, 0.6, 0.7, 0.8), key=lambda f: ((T.rls_predict(vu, forget=f) - vy) ** 2).mean()
    )
    r = float(np.sqrt(((T.rls_predict(u, forget=ff) - y) ** 2).mean() / y.var()))
    out["rls"] = {"forget": ff, "nrmse": r}
    out["peak_rss_mb"] = {}
    for m in ("P2_x", "gru_params", "gru_states", "hebbian", "fwp"):
        code = (
            "import common as C;"
            f"C.train('assoc','{m}',seed=1,lr=.01,steps=20);"
            "t=open('/proc/self/status').read();"
            "print(int(t.split('VmHWM:')[1].split()[0])/1024)"
        )
        r = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            cwd=C.ROOT / "benchmarks/physarum",
            check=True,
        )
        out["peak_rss_mb"][m] = float(r.stdout.split()[-1])
    (C.ART / "posthoc.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        if isinstance(v, dict) and "a" in v:
            print(
                k,
                round(v["a"], 3),
                round(v["b"], 3),
                f"{v['lower_by']:+.1%}",
                np.round(v["ci"], 3),
                v["better"],
                np.round(v["a_seeds"], 3),
            )
        else:
            print(k, json.dumps(v, default=float))


if __name__ == "__main__":
    main()
