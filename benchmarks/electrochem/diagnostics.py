"""Diagnostics on training and validation cells only."""

import json
import pickle

import common as C
import jax
import jax.numpy as jnp
import numpy as np

from birn.electrochem import data as D
from birn.electrochem import states as S
from birn.electrochem import voltage as V


def load(name):
    sel = json.loads((C.ROOT / "configs/electrochem/electrochem_v1_selection.json").read_text())[
        "models"
    ][name]
    out = []
    for f in sel["files"]:
        _, spec, m = pickle.loads((C.ART / "validation" / f).read_bytes())
        out.append(m if "net" in m else m | {"spec": spec})
    return out, sel


def main():
    tr, va = C.batches("train", "valid")
    out = {}
    # learned constants across seeds
    for n in ("H1_inventory", "H_learned", "E1_inventory", "E0_kinetics", "BIRN_BCS"):
        out[n] = []
        for m in load(n)[0]:
            r = {}
            for k, v in m["theta"].items():
                name = {"tau_s": "tau", "tau_p": "tau_total"}.get(k, k)
                r[k] = np.asarray(v if k == "w" else S.bounded(v, name)).round(4).tolist()
            out[n].append(r)
        print(n, *out[n], sep="\n   ")
    # identifiability: refit E1 with imposed exchange current and resistance
    m = load("E0_kinetics")[0][0]
    out["profile"] = []
    for u0 in (0.02, 0.1, 1.0, 10.0, 50.0):
        for rho in (0.001, 0.02, 0.15):
            th = {"u0": S.unbounded(u0, "u0"), "rho": S.unbounded(rho, "rho")}
            c = V._fit_eval(m["spec"], th, *V._split(tr), 1e-6)[1]
            e = V.metrics(
                V.predict({"spec": m["spec"], "theta": th, "coef": np.asarray(c)}, va), va
            )["macro"][0]
            out["profile"].append([u0, rho, e])
    p = np.array(out["profile"])[:, 2]
    print(
        "validation MAE over u0 0.02-50, rho 0.001-0.15:", p.min().round(3), "to", p.max().round(3)
    )
    # half-step convergence with interpolated current, scored at the original samples
    fine = {k: v.copy() for k, v in D.load_discharge(C.DATA, ("train",)).items()}
    e = {"C": 0.0, "S_exact": 0.0, "S_implicit": 0.0, "x": 0.0}
    for k in list(fine)[:12]:
        t, i, v = fine[k].T
        tf = np.sort(np.r_[t, (t[1:] + t[:-1]) / 2])
        half = {k: np.c_[tf, np.interp(tf, t, i), np.interp(tf, t, v)]}
        cells = D.load_cells(C.DATA)
        a, b = (D.make_batch(q, cells) for q in ({k: fine[k]}, half))
        g = lambda q, f: np.asarray(f(jnp.asarray(q["dt"][0]), jnp.asarray(q["feed"][0])))  # noqa: E731
        tau = jnp.array([0.015, 0.08, 0.35])
        for n, f in (
            ("C", lambda d, u: S.parallel_states(d, u, tau)),
            ("S_exact", lambda d, u: S.cascade_states(d, u, 0.12, 3)),
            ("S_implicit", lambda d, u: S.cascade_states(d, u, 0.12, 3, True)),
        ):
            e[n] = max(e[n], abs(g(a, f) - g(b, f)[::2]).max())
        e["x"] = max(e["x"], abs(a["x"][0] - b["x"][0][::2]).max())
    out["half_step_max_change"] = e
    print("max state change at half step", {k: f"{v:.1e}" for k, v in e.items()})
    # plug flow at fixed residence time: change of the outlet with N on one trace
    b1 = {k: jnp.asarray(tr[k][0]) for k in V.FIELDS}
    o = {
        n: np.asarray(S.cascade_states(b1["dt"], b1["feed"], 0.36 / n, n))[:, -1]
        for n in (4, 8, 16, 32)
    }
    out["plug_flow_max_change"] = {
        f"{a}->{2 * a}": float(abs(o[a] - o[2 * a]).max()) for a in (4, 8, 16)
    }
    print("plug flow outlet change", out["plug_flow_max_change"])
    # oracle: per-trace inventory fitted to the measured voltage itself (NOT a valid predictor)
    for n in ("E1_inventory", "H1_inventory"):
        m = load(n)[0][0]
        f = jax.jit(jax.vmap(lambda z, s, q=m: _shift(q, z, s)))
        zb = {k: jnp.asarray(va[k]) for k in V.FIELDS}
        best, arg = np.full(len(va["v"]), np.inf), np.zeros(len(va["v"]))
        for s in np.linspace(-0.12, 0.12, 97):
            p = np.asarray(f(zb, jnp.full(len(best), s)))
            err = (1000 * abs(p - va["v"]) * va["w"]).sum(1)
            arg, best = np.where(err < best, s, arg), np.minimum(err, best)
        out[f"oracle_{n}"] = {"MAE": float(best.mean()), "log_shift_sd": float(arg.std())}
        print("oracle inventory", n, out[f"oracle_{n}"])
    # does the GRU use the small measured current differences?
    ms, _ = load("gru8")
    flat = va | {"u": np.ones_like(va["u"]), "x": va["t"].copy()}
    out["gru_nominal_current"] = float(
        np.mean([V.metrics(V.predict(m, flat), va)["macro"][0] for m in ms])
    )
    print("gru8 with current replaced by exactly 1C:", out["gru_nominal_current"])
    # leave one training cell out, fixed settings, no checkpoint selection on the left-out cell
    keys = list(D.load_discharge(C.DATA, ("train",)))
    traces, cells = D.load_discharge(C.DATA, ("train",)), D.load_cells(C.DATA)
    spec = C.PILOT | C.TUNED
    for n in (
        "E0",
        "H_fixed",
        "E1_inventory",
        "H1_inventory",
        "E1_matched16_scaled",
        "spline_cross",
        "gru8",
    ):
        reg = load(n)[1]["reg"]
        per = {}
        for c in dict.fromkeys(k[0] for k in keys):
            a = D.make_batch(traces, cells, [k for k in keys if k[0] != c], 130)
            z = D.make_batch(traces, cells, [k for k in keys if k[0] == c], 130)
            m = (
                V.fit_neural((n[:3], int(n[3:])), a, wd=reg)
                if n == "gru8"
                else V.fit(spec[n], a, lam=reg)
            )
            per[c] = float(V.metrics(V.predict(m, z), z)["macro"][0])
        out[f"loco_{n}"] = per
        print(
            "leave-one-cell-out",
            n,
            round(np.mean(list(per.values())), 2),
            np.round(list(per.values()), 1),
            flush=True,
        )
    (C.ART / "diagnostics.json").write_text(json.dumps(out, indent=1, default=float))


def _shift(m, z, s):
    th = m["theta"] | {"w": jnp.asarray(m["theta"]["w"]).at[0].add(s)}
    a, loss = V.features(m["spec"], th, z)
    return a @ jnp.asarray(m["coef"]) - loss


if __name__ == "__main__":
    main()
