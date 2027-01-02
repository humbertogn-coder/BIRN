"""R4 on the small-world checkpoints (18 nodes, 36 edges, 117 dormant pairs), and R3 for the
two trained topologies. The activation threshold is selected on validation."""

import json

import arms as A
import core as K
import jax
import jax.numpy as jnp
import numpy as np

from birn.recovery import mechanisms as ME

CFG = json.loads((K.ROOT / "configs/recovery/self_repair_v1.json").read_text())
T = (0, 10, 20)


def extended(net):
    """Parameters and state map on all pairs; dormant pairs get the average trained edge."""
    pairs = K.complete(net.n)
    pos = {tuple(e): i for i, e in enumerate(pairs.tolist())}
    idx = np.array([pos[tuple(e)] for e in net.edges.tolist()])
    core = dict(net.core)
    for k in ("d0", "beta", "dmax", "k"):
        core[k] = jnp.full(len(pairs), net.core[k].mean()).at[idx].set(net.core[k])
    return pairs, idx, core


@jax.jit
def run(core, head, b, pool, c_ref, theta, x, d, units, uq):
    def one(unit, x, d, q):
        ea = (jnp.abs(b) @ unit) > 1.5
        s = {"x": x * unit, "D": d * ea}
        step = lambda st, u: ME.regeneration_step(  # noqa: E731
            b, core, st, u, pool=pool, unit=unit, c_ref=c_ref, theta=theta
        )

        def query(st):
            def f(a, v):
                a, feat = step(a, v)
                return a, K.N.head_apply(head, feat, v)

            return jax.lax.scan(f, st, q)[1]

        out, n = [query(s)], [jnp.sum(s["D"] > 0)]
        for _ in range(2):
            s = jax.lax.scan(lambda a, _: (step(a, 0 * q[0])[0], None), s, None, length=10)[0]
            out.append(query(s))
            n.append(jnp.sum(s["D"] > 0))
        return jnp.stack(out), jnp.stack(n)

    return jax.vmap(jax.vmap(one, (None, 0, 0, 0)), (0, None, None, None))(units, x, d, uq)


def main():
    out = {}
    nets = [K.Net("P2_small_world", s) for s in CFG["seeds"]]
    auxs = [A.calibration(n) for n in nets]

    def score(split, thetas, ne, nm):
        res = {t: [] for t in thetas}
        for net, aux in zip(nets, auxs, strict=True):
            pairs, idx, core = extended(net)
            b = jnp.asarray(K.X.incidence(pairs, net.n), jnp.float32)
            u, y = K.episodes(split, ne, seed=21)
            s = K.encode(net, u)
            d = jnp.zeros((ne, len(pairs))).at[:, idx].set(s["D"])
            pool = jnp.ones(len(pairs), bool).at[idx].set(False)
            m = A.masks(net, 4, nm, 30)
            for t in thetas:
                q, n = run(
                    core,
                    net.head,
                    b,
                    pool,
                    aux["c_ref"],
                    t,
                    s["x"],
                    d,
                    jnp.asarray(m),
                    jnp.asarray(u[:, -4:]),
                )
                a = K.scores(np.asarray(q), y[:, None])[0]
                res[t].append([*(100 * a.mean((0, 1))), *np.asarray(n).mean((0, 1))])
        return {t: np.array(v) for t, v in res.items()}

    val = score("val", (1.0, *CFG["R4_theta_grid"]), 192, 5)
    best = max(CFG["R4_theta_grid"], key=lambda t: val[t][:, 1].mean())
    print("validation t10", {t: v[:, 1].mean().round(1) for t, v in val.items()}, "->", best)
    test = score("test", (1.0, best), 512, 10)
    for t, v in test.items():
        print(
            "test theta",
            t,
            "acc t0,t10,t20",
            v[:, :3].mean(0).round(1),
            "active",
            v[:, 3:].mean(0).round(1),
            "t10 seeds",
            v[:, 1].round(1),
        )
        out[str(t)] = v.tolist()
    for net, aux in zip(nets, auxs, strict=True):
        u, y = K.episodes("test", 512, seed=21)
        s = K.encode(net, u)
        for lab, init, k in (
            ("R0", K.removed, 4),
            ("R5", A.R5, 4),
            ("mean", A.mean_replacement, 4),
            ("intact", K.removed, 0),
        ):
            q = K.evaluate(net, s, A.masks(net, k, 10, 30), u, (0, 10), init, K._identity, aux)
            out.setdefault(f"small_world {lab}", []).append(
                (100 * K.scores(q, y)[0].mean((1, 2))).tolist()
            )
    for k, v in out.items():
        if k.startswith("small"):
            print(k, np.mean(v, 0).round(1))
    out["theta"], out["severity"] = best, nets[0].report(A.masks(nets[0], 4, 10, 30)[0])
    (K.ART / "regenerate.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
