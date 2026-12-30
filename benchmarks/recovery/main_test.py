"""Frozen test evaluation, experiments A-E (docs/SELF_REPAIR_PROTOCOL.md).

python benchmarks/recovery/main_test.py {A,B,C,D,E,target,cost} [--smoke]
"""

import json
import sys
import time

import arms as A
import core as K
import jax
import jax.numpy as jnp
import numpy as np

CFG = json.loads((K.ROOT / "configs/recovery/self_repair_v1.json").read_text())
SMOKE = "--smoke" in sys.argv
SPLIT, NE, NM = ("val", 64, 3) if SMOKE else ("test", CFG["episodes"], CFG["masks"])
CONV = ("gru_params", "gru_states", "lstm", "hebbian", "fwp")
MODELS = ("P2_x", "P2_linear_lr03", *CONV)
F = CFG["frozen"]


def setup(name, seed, variant="", ep=1):
    net = K.Net(name, seed, variant)
    aux = A.calibration(net) | {"gamma": F["R1"]["gamma"], "rho": F["R2"]["rho"], "p": F["R2"]["p"]}
    u, y = K.episodes(SPLIT, NE, delay=CFG["delay"], seed=ep)
    return net, aux, u, y, K.encode(net, u)


def arms(net, full=True):
    I = K._identity
    if net.family != "physarum":
        g = lambda w: (A.generic(w, net), I)  # noqa: E731
        return {
            "R0": (K.removed, I),
            "static": g("static"),
            "mean": g("mean"),
            "random": g("random"),
        }
    out = {
        "R0": (K.removed, I),
        "R2": (K.removed, A.r2_fixed),
        "R5": (A.R5, I),
        "mean": (A.mean_replacement, I),
    }
    if full:
        out |= {
            "R1": (K.removed, A.r1), "uniform": (A.uniform, I), "R5_static": (A.R5_STATIC, I),
            "zero": (A.REPLACE["zero", "small"], I), "random": (A.generic("random", net), I),
            "neighbor": (A.REPLACE["neighbor", "local"], I),
            "R5_new_random": (A.R5_RANDOM_STATIC, I), "R5_spare": (A.R5_SPARE, I),
            "R6": (A.R5, A.r2_fixed),
        }  # fmt: skip
    return out


def count(net, frac):
    return min(net.units - 1, max(1, round(frac * net.units)))


def store(tag, res):
    d = K.ART / ("smoke" if SMOKE else "test")
    d.mkdir(exist_ok=True)
    np.savez_compressed(d / f"{tag}.npz", **res)


def acc(pred, y):
    a, e = K.scores(pred, y)
    return a.astype(np.float32), e.astype(np.float32)


def exp_a():
    res = {}
    for name in (*MODELS, "P2_small_world"):
        for seed in CFG["seeds"]:
            net = K.Net(name, seed)
            for d in CFG["forgetting_delays"]:
                pool = K.C.TRAIN_KEYS if SMOKE else K.C.TEST_KEYS
                rng = np.random.default_rng([88001, 50, d])
                u, y = K.T.association(rng, pool, NE, delay=d, pad=max(0, 20 - d))
                q = np.asarray(
                    jax.jit(jax.vmap(lambda a, n=net: K.N.rollout(n.model, n.params, a)[1][1]))(u)
                )
                a, e = acc(q[:, -4:], y)
                res[f"{name}|{seed}|{d}"] = np.array([a.mean(), e.mean()])
    store("A", res)


def exp_b():
    res = {}
    for name in MODELS:
        for seed in CFG["seeds"]:
            net, aux, u, y, s = setup(name, seed)
            for fr in (0.0, *CFG["fractions"]):
                m = A.masks(net, count(net, fr) if fr else 0, NM, 10 + seed)
                rep = net.report(m[0])
                for arm, (init, rule) in arms(net, False).items():
                    if arm in ("R2",) or (arm == "random"):
                        continue
                    a, e = acc(K.evaluate(net, s, m, u, (0, 10), init, rule, aux), y)
                    res[f"{name}|{seed}|{fr}|{arm}"] = np.array(
                        [
                            *a.mean((1, 2)),
                            *e.mean((1, 2)),
                            rep["units"],
                            rep["states"],
                            rep["connections"],
                        ]
                    )
    store("B", res)


def exp_c():
    res = {}
    for name in MODELS:
        for seed in CFG["seeds"]:
            net, aux, u, y, s = setup(name, seed)
            m = A.masks(net, count(net, CFG["primary"]["fraction"]), NM, 20 + seed)
            full = np.ones((1, net.units), np.float32)
            times = tuple(CFG["recovery_times"])
            for arm, (init, rule) in arms(net).items():
                a, e = acc(K.evaluate(net, s, m, u, times, init, rule, aux), y)
                res[f"{name}|{seed}|{arm}|acc"], res[f"{name}|{seed}|{arm}|mse"] = a, e
                a, e = acc(K.evaluate(net, s, full, u, times, init, rule, aux), y)
                res[f"{name}|{seed}|{arm}|intact"] = a[:, 0]
            res[f"{name}|{seed}|severity"] = np.array(list(net.report(m[0]).values()))
    store("C", res)


def targets(net, aux):
    """Unit order per criterion from validation statistics only (first = removed first)."""
    e = np.asarray(net.edges)
    u, y = K.episodes("val", 512, seed=3)
    s = K.encode(net, u)
    ab = np.abs(np.asarray(net.b))
    dm = np.asarray(aux["mean_D"])
    flux = np.abs(np.asarray(s["D"]) * (np.asarray(s["x"]) @ np.asarray(net.b).T)).mean(0)
    w = np.zeros((net.units, net.units))
    w[e[:, 0], e[:, 1]] = w[e[:, 1], e[:, 0]] = dm
    central = np.abs(np.linalg.eigh(w)[1][:, -1])
    one = A.masks(net, 1, net.units, 0)
    drop = np.zeros(net.units)
    a, _ = acc(K.evaluate(net, s, one, u, aux=aux), y)
    drop[(1 - one).argmax(1)] = -a[0].mean(1)
    return {
        "conductance": np.argsort(-(ab.T @ dm)), "flux": np.argsort(-(ab.T @ flux)),
        "centrality": np.argsort(-central), "importance": np.argsort(-drop),
        "least_important": np.argsort(drop),
    }  # fmt: skip


def exp_target():
    res = {}
    for seed in CFG["seeds"]:
        net, aux, u, y, s = setup("P2_x", seed)
        for crit, order in targets(net, aux).items():
            for k in (1, 2, 3, 5):
                m = np.ones((1, net.units), np.float32)
                m[0, order[:k]] = 0
                for arm, (init, rule) in arms(net, False).items():
                    a, _ = acc(K.evaluate(net, s, m, u, (0, 10), init, rule, aux), y)
                    res[f"{seed}|{crit}|{k}|{arm}"] = a.mean((1, 2))
    store("target", res)


def exp_d():
    """1 node every 10 steps up to 5, against 5 at once with equal elapsed time."""
    res = {}
    blank = np.zeros((NE, 10, K.N_IN), np.float32)
    for seed in CFG["seeds"]:
        net, aux, u, y, s = setup("P2_x", seed)
        rng = np.random.default_rng([31, seed])
        orders = [rng.permutation(net.units)[:5] for _ in range(NM)]
        for arm in ("R0", "R2", "R5"):
            init, rule = arms(net, False)[arm]
            for i, order in enumerate(orders):
                st, dead = s, []
                for r in range(5):
                    dead = [*dead, order[r]] if arm != "R5" else [order[r]]
                    m = np.ones((1, net.units), np.float32)
                    m[0, dead] = 0
                    st, _ = K.play(net, st, m, blank, init, rule, aux)
                    st = jax.tree_util.tree_map(lambda v: v[0], st)
                    alive = m if arm != "R5" else np.ones_like(m)
                    a, _ = acc(K.evaluate(net, st, alive, u, (0,), K.removed, rule, aux), y)
                    res[f"{seed}|{arm}|gradual|{i}|{r + 1}"] = a.mean()
            m = np.ones((NM, net.units), np.float32)
            for i, o in enumerate(orders):
                m[i, o] = 0
            a, _ = acc(K.evaluate(net, s, m, u, (50,), init, rule, aux), y)
            res[f"{seed}|{arm}|early|all|5"] = a.mean()
            full = np.ones((1, net.units), np.float32)
            late, _ = K.play(net, s, full, np.concatenate([blank] * 4, 1), K.removed, rule, aux)
            late = jax.tree_util.tree_map(lambda v: v[0], late)
            a, _ = acc(K.evaluate(net, late, m, u, (10,), init, rule, aux), y)
            res[f"{seed}|{arm}|late|all|5"] = a.mean()
        a, _ = acc(K.evaluate(net, s, full, u, (10, 20, 30, 40, 50), aux=aux), y)
        res[f"{seed}|intact"] = a.mean((1, 2))
    store("D", res)


def bilinear(st, u):
    """Features ``(1, x, D) outer query key`` for every query: (episodes * 4, dims)."""
    z = np.concatenate([np.asarray(st[k]).reshape(len(u), -1) for k in ("x", "D")], 1)
    z = np.concatenate([np.ones((len(z), 1)), z], 1)
    q = u[:, -4:, :8]
    return np.einsum("ei,eqj->eqij", z, q).reshape(len(u) * 4, -1)


def exp_e():
    res = {}
    n_tr = 256 if SMOKE else 4096
    for name in ("P2_x", "hebbian", "fwp"):
        for seed in CFG["seeds"]:
            net, aux, u, y, s = setup(name, seed)
            k = count(net, 0.2)
            m = A.masks(net, k, NM, 20 + seed)
            u2, y2 = K.episodes(SPLIT, NE, delay=20, seed=2)
            blank = np.zeros((NE, 10, K.N_IN), np.float32)
            both = np.concatenate([blank, u2, u[:, -4:]], 1)
            jobs = {"intact": (np.ones((1, net.units), np.float32), K.removed, K._identity)}
            jobs |= {
                a: (m, *arms(net, False)[a])
                for a in ("R0", "R2", "R5", "static")
                if a in arms(net, False)
            }
            for arm, (mm, init, rule) in jobs.items():
                old, _ = acc(K.evaluate(net, s, mm, u, (10,), init, rule, aux), y)
                parts = [
                    np.asarray(K.play(net, s, mm[i : i + 1], both, init, rule, aux)[1])
                    for i in range(len(mm))
                ]
                q = np.concatenate(parts)
                new, _ = acc(q[..., -8:-4], y2)
                after, _ = acc(q[..., -4:], y)
                res[f"{name}|{seed}|{arm}|tasks"] = np.array([old.mean(), new.mean(), after.mean()])
            # diagnostic decoder: is the information still in the surviving states?
            ut, yt = K.episodes("val", n_tr, delay=20, seed=4)
            st = K.encode(net, ut)
            for arm, (mm, init, rule) in jobs.items():
                if arm not in ("intact", "R0", "R5"):
                    continue
                out = []
                for i in range(min(5, len(mm))):
                    z = []
                    for a, b in ((st, ut), (s, u)):
                        e, _ = K.play(
                            net,
                            a,
                            mm[i : i + 1],
                            np.zeros((len(b), 10, K.N_IN), np.float32),
                            init,
                            rule,
                            aux,
                        )
                        z.append(bilinear(jax.tree_util.tree_map(lambda v: v[0], e), b))
                    sd = z[0].std(0) + 1e-8
                    tr, te = z[0] / sd, z[1] / sd
                    cut = int(0.8 * len(tr))
                    t = yt.reshape(-1)

                    def fit(a, b, lam):
                        return np.linalg.solve(a.T @ a + lam * np.eye(a.shape[1]), a.T @ b)

                    lam = min(
                        (1e1, 1e2, 1e3, 1e4),
                        key=lambda q: np.mean(
                            (tr[cut:] @ fit(tr[:cut], t[:cut], q) - t[cut:]) ** 2
                        ),
                    )
                    out.append(np.mean((te @ fit(tr, t, lam) > 0) == (y.reshape(-1) > 0)))
                res[f"{name}|{seed}|{arm}|decoder"] = np.array(out)
    store("E", res)


def exp_cost():
    """Time per step and sequence of the recovery phase (100 steps, 4 masks x 1024 episodes)."""
    res = {}
    for name in MODELS:
        net, aux, _u, _y, s = setup(name, 0)
        m = A.masks(net, count(net, 0.2), 4, 1)
        jobs = arms(net)
        jobs = {a: jobs[a] for a in jobs if a in ("R0", "R1", "R2", "R5", "R6", "static")}
        b = np.zeros((NE, 100, K.N_IN), np.float32)
        t = {a: [] for a in jobs}
        for rep in range(6):  # interleaved, first pass discarded (compilation)
            for a, (init, rule) in jobs.items():
                t0 = time.perf_counter()
                jax.block_until_ready(K.play(net, s, m, jnp.asarray(b), init, rule, aux))
                if rep:
                    t[a].append(time.perf_counter() - t0)
        for a in jobs:
            res[f"{name}|{a}"] = np.median(t[a]) / (100 * len(m) * NE) * 1e6
    store("cost", res)


if __name__ == "__main__":
    for e in sys.argv[1].split(","):
        t0 = time.process_time()
        {
            "A": exp_a,
            "B": exp_b,
            "C": exp_c,
            "D": exp_d,
            "E": exp_e,
            "target": exp_target,
            "cost": exp_cost,
        }[e]()
        print(e, "done", round(time.process_time() - t0), "cpu s", flush=True)
