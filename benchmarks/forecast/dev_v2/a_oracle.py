# ruff: noqa  (exploratory development script, kept as run; see README.md)
"""A. Is the error structural (model) or inferential (early window)? Train ude_mlp and neural
with frozen v1 configs (checkpoint on v1 val), then fit latents on the FULL trajectory."""
import sys, time
import numpy as np, jax, jax.numpy as jnp
from common import *
import optimistix as optx

name = sys.argv[1]  # ude_mlp / neural / phys
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
sel = run.load_cfg(ROOT / "configs/forecast/forecast_v1_selection.json")["selected"][name]
d = load_data()
t0 = time.time()
spec, params, hist = run.fit_fleet_model(name, sel, seed, d)
print(name, "trained", round(time.time() - t0), "s")
g = params[0]
res = {"config": sel, "params": jax.tree_util.tree_map(np.asarray, params[0])}
mq, me, mr = F.full_masks()
sd = F.z_prior_sd(spec)
sig = sel["sig_eps"]

def residuals(z, args):
    ev, q, eps, rpt = args
    qp, ep, rp = F.observe(F.simulate(spec, g, z, ev))
    parts = [jnp.sqrt(mq) * (qp - q) / F.SIGMA_Q, jnp.sqrt(mr) * (rp - rpt) / F.SIGMA_Q, z / sd]
    if sig is not None:
        parts.insert(1, jnp.sqrt(me) * (ep - eps) / sig)
    return jnp.concatenate(parts)

@jax.jit
def solve(z0, ev, q, eps, rpt):
    return jax.vmap(lambda a, b_, c, d_, e: optx.least_squares(residuals, optx.LevenbergMarquardt(rtol=1e-8, atol=1e-8), a, args=(b_, c, d_, e), max_steps=200, throw=False).value)(z0, ev, q, eps, rpt)

for s in ("dev", "dev_ood"):
    b = d.batches[s]
    fb = run._fleet_batch(b)
    qf, rf, zf = F.forecast(spec, params, fb, sig_eps=sig)
    zo = np.asarray(solve(jnp.asarray(zf), jnp.asarray(b["events"]), jnp.asarray(b["q"]), jnp.asarray(b["eps"]), jnp.asarray(b["rpt"])))
    qo, ro = F.predict(spec, params, zo, fb)
    res[s] = {"q_fore": qf, "q_oracle": qo, "z_fore": zf, "z_oracle": zo}
    print(f"{s}: forecast {rmse(qf, b).mean():.3f}  full-trajectory latents {rmse(qo, b).mean():.3f}  (median {np.median(rmse(qf,b)):.3f} / {np.median(rmse(qo,b)):.3f})")
save(f"a_{name}_s{seed}", res)
