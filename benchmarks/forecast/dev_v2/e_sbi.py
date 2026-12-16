# ruff: noqa  (exploratory development script, kept as run; see README.md)
"""E. Amortized simulation-based inference: train the latent encoder on cells simulated by the
fitted hybrid model (latents resampled from full-trajectory fits of the training cells, random
protocols from the training ranges, the measurement noise model), then forecast real cells."""
import sys, time, numpy as np, jax, jax.numpy as jnp, optax
from common import *
N_SIM = int(sys.argv[1]) if len(sys.argv) > 1 else 6000
JIT = float(sys.argv[2]) if len(sys.argv) > 2 else 0.3      # KDE jitter (fraction of sd)
HID = int(sys.argv[3]) if len(sys.argv) > 3 else 64
REAL_W = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0   # weight of real training cells
seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
A = load("a_ude_mlp_s0"); Z = load("b_zoracle")
sel = A["config"]
spec = F.Spec(physics=True, correction="mlp", latents="amortized", seed=0)
g = jax.tree_util.tree_map(jnp.asarray, A["params"])
d = load_data()
rng = np.random.default_rng(seed)
zt = Z["train"]; zsd = zt.std(0)
idx = rng.integers(0, len(zt), N_SIM)
z_sim = zt[idx] + JIT * zsd * rng.normal(size=(N_SIM, zt.shape[1]))
temps = rng.uniform(10, 40, (N_SIM, 5)); rates = rng.uniform(0.3, 1.0, (N_SIM, 5))
ev = np.stack([D.events(t, r) for t, r in zip(temps, rates)])
t0 = time.time()
sim = jax.jit(jax.vmap(lambda z, e: F.observe(F.simulate(spec, g, z, e))))
outs = [sim(jnp.asarray(z_sim[i:i + 500]), jnp.asarray(ev[i:i + 500])) for i in range(0, N_SIM, 500)]
q_true = np.concatenate([np.asarray(o[0]) for o in outs]); eps_true = np.concatenate([np.asarray(o[1]) for o in outs]); r_true = np.concatenate([np.asarray(o[2]) for o in outs])
print("simulated", N_SIM, "cells in", round(time.time() - t0), "s", flush=True)
sq = CFG["noise"]["capacity_ah"] / D.NOMINAL_AH
fake = {"q": q_true + rng.normal(0, sq, q_true.shape), "eps": eps_true + rng.normal(0, CFG["noise"]["inefficiency"], eps_true.shape),
        "rpt": r_true + rng.normal(0, sq, r_true.shape), "temps": temps, "rates": rates}
raw = F.encoder_features(fake)
mu, sd = d.batches["train"]["enc_raw"].mean(0), d.batches["train"]["enc_raw"].std(0) + 1e-9
X = (raw - mu) / sd
mq, me, mr = F.full_masks()
key = jax.random.PRNGKey(seed)
enc = F.mlp_init(key, [X.shape[1], HID, HID, spec.n_z], scale_last=0.1)
def cell_loss(p, x, ev_, q_, r_):
    z = F.mlp_apply(p, x)
    qp, _, rp = F.observe(F.simulate(spec, g, z, ev_))
    return jnp.sum(mq * (qp - q_) ** 2) + jnp.sum(mr * (rp - r_) ** 2)
tr = d.batches["train"]
def loss(p, xb, evb, qb, rb):
    l = jnp.mean(jax.vmap(cell_loss, (None, 0, 0, 0, 0))(p, xb, evb, qb, rb))
    if REAL_W > 0:
        l = l + REAL_W * jnp.mean(jax.vmap(cell_loss, (None, 0, 0, 0, 0))(p, jnp.asarray(tr["enc"]), jnp.asarray(tr["events"]), jnp.asarray(tr["q"]), jnp.asarray(tr["rpt"])))
    return l * 1e4
STEPS, BS = 3000, 256
sched = optax.cosine_decay_schedule(3e-3, STEPS, alpha=0.05)
tx = optax.chain(optax.clip_by_global_norm(10.0), optax.adamw(sched, weight_decay=1e-4))
st = tx.init(enc)
@jax.jit
def step(p, st, xb, evb, qb, rb):
    l, gr = jax.value_and_grad(loss)(p, xb, evb, qb, rb)
    u, st = tx.update(gr, st, p)
    return optax.apply_updates(p, u), st, l
va = d.batches["val"]
def score(p, s):
    b = d.batches[s]
    z = np.asarray(jax.vmap(lambda x: F.mlp_apply(p, x))(jnp.asarray(b["enc"])))
    q, _ = F.predict(spec, (g, None), z, run._fleet_batch(b))
    return rmse(q, b).mean()
best, bs_ = enc, np.inf
Xj, evj, qj, rj = jnp.asarray(X), jnp.asarray(ev), jnp.asarray(q_true), jnp.asarray(r_true)
for i in range(STEPS):
    bi = rng.integers(0, N_SIM, BS)
    enc, st, l = step(enc, st, Xj[bi], evj[bi], qj[bi], rj[bi])
    if (i + 1) % 250 == 0:
        v = score(enc, "val")
        if v < bs_: best, bs_ = enc, v
        print(f"  step {i+1} loss {float(l):.3f} val {v:.3f}", flush=True)
tag = f"n{N_SIM}_j{JIT}_h{HID}_r{REAL_W}_s{seed}"
res = {}
for s in ("dev", "dev_ood"):
    b = d.batches[s]
    z = np.asarray(jax.vmap(lambda x: F.mlp_apply(best, x))(jnp.asarray(b["enc"])))
    q, _ = F.predict(spec, (g, None), z, run._fleet_batch(b))
    res[s] = q
    print(f"SBI {tag} {s}: {rmse(q, b).mean():.3f}", flush=True)
print("seconds", round(time.time() - t0))
save(f"e_sbi_{tag}", res)
