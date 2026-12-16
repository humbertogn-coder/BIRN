"""Fleet sequence models for forecast-v1 (JAX): physics, hybrid (universal differential
equations) and neural models sharing one event-driven simulator.

Every model maps a cell's event table (protocol) and its latent vector ``z`` to the lithium
loss ``L``, an active-material-loss proxy ``M`` and the observed quantities (discharge capacity
per cycle, inefficiency, RPT capacity). Global parameters are shared by the fleet; ``z`` is
per cell. ``z`` is obtained either per cell (``map``: free during training, MAP on the early
window at test time with the empirical prior of the training latents) or by an encoder of the
early window (``amortized``: trained end to end on full trajectories, so that the model is
trained exactly as it is used).

Physics (textbook rate laws, activation energies stored as Ea / 50 kJ/mol)::

    SEI      s' = sqrt(s^2 + 2 k_s e^{z_s} A(T, Ea_s) dt),   dL_sei = s' - s
    plating  dL_pl = k_p e^{z_p} A(T, Ea_p) I^alpha  per charge
    LAM      dM = k_m e^{z_m} A(T, Ea_m) I^beta     per cycle
    capacity q = c0 + z_c + c1 tau + c2 tau^2 - L - w_m M (+ correction),  tau = (T - 25 C)/15 K
    RPT      r = c_rpt + z_c - L - w_r M
    inefficiency of cycle n ~ dL_{n+1} / q_n

Corrections (``correction``):

* ``none``: physics only;
* ``mlp``: universal differential equation, extra non-negative loss rate
  ``softplus(MLP(features, e))`` and a signed capacity correction ``MLP(features, e)``;
* ``kan``: the same with Kolmogorov-Arnold layers (Gaussian radial-basis edge functions);
* ``sparse``: sparse symbolic correction (SINDy-like): non-negative combination of a library
  of candidate loss-rate terms and signed capacity terms, with an L1 penalty;
* ``neural``: no physics at all (``physics=False``), the loss rate and capacity are MLPs of
  the same features (a neural ODE in the loss state) - the black-box control.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
import optax

from birn.forecast import data as D

jax.config.update("jax_enable_x64", True)

R_KJ = 8.314462618e-3
EA_UNIT = 50.0
T_REF = 298.15
SIGMA_Q = 5e-4
LIB_EA = (-60.0, -30.0, 0.0, 30.0, 60.0, 90.0)
LIB_CYC_EA = (-60.0, -30.0, 0.0, 30.0)
N_FEAT = 7
N_E = 2  # extra per-cell latents for corrections


def _arr(t, ea_units):
    return jnp.exp(-ea_units * EA_UNIT / R_KJ * (1.0 / t - 1.0 / T_REF))


def _arr_kj(t, ea):
    return jnp.exp(-ea / R_KJ * (1.0 / t - 1.0 / T_REF))


# ------------------------------------------------------------------- small networks
def mlp_init(key, sizes, scale_last=0.1):
    keys = jax.random.split(key, len(sizes) - 1)
    layers = []
    for i, (k, a, b) in enumerate(zip(keys, sizes[:-1], sizes[1:], strict=True)):
        w = jax.random.normal(k, (a, b)) / np.sqrt(a)
        if i == len(sizes) - 2:
            w = w * scale_last
        layers.append({"w": w, "b": jnp.zeros(b)})
    return layers


def mlp_apply(layers, x):
    for i, l in enumerate(layers):
        x = x @ l["w"] + l["b"]
        if i < len(layers) - 1:
            x = jnp.tanh(x)
    return x


KAN_GRID = jnp.linspace(-2.5, 2.5, 7)


def kan_init(key, sizes, scale_last=0.1):
    keys = jax.random.split(key, len(sizes) - 1)
    layers = []
    for i, (k, a, b) in enumerate(zip(keys, sizes[:-1], sizes[1:], strict=True)):
        k1, k2 = jax.random.split(k)
        s = scale_last if i == len(sizes) - 2 else 1.0
        layers.append(
            {
                "c": s * 0.1 * jax.random.normal(k1, (a, KAN_GRID.size, b)),
                "w": s * jax.random.normal(k2, (a, b)) / np.sqrt(a),
                "b": jnp.zeros(b),
            }
        )
    return layers


def kan_apply(layers, x):
    """Kolmogorov-Arnold layers: y_j = sum_i [w_ij silu(x_i) + sum_k c_ikj phi_k(x_i)]."""
    for l in layers:
        phi = jnp.exp(-(((x[..., None] - KAN_GRID) / 0.8) ** 2))  # (..., a, G)
        x = jnp.einsum("...ag,agb->...b", phi, l["c"]) + jax.nn.silu(x) @ l["w"] + l["b"]
    return x


T_CLIP = (283.15, 313.15)  # training range of the segment temperatures (K)
I_CLIP = (0.3, 1.0)  # training range of the charge rates (C)


def _features(t, ic, L, s, M, tau_h, clip=False):
    """Standardised inputs of the corrections. ``clip``: temperature and charge rate held at
    the edges of the training range, so that the learned correction does not extrapolate
    (the physics terms still see the true conditions)."""
    if clip:
        t = jnp.clip(t, *T_CLIP)
        ic = jnp.where(ic > 0, jnp.clip(ic, *I_CLIP), ic)
    return jnp.stack(
        [
            (t - T_REF) / 15.0,
            ic,
            10.0 * L,
            10.0 * s,
            100.0 * M,
            tau_h / 1000.0,
            jnp.sqrt(tau_h / 1000.0),
        ]
    )


def _library(t, ic, hours, L, is_cyc):
    cal = [hours * _arr_kj(t, ea) / 4.5 for ea in LIB_EA]
    cyc = [
        is_cyc * jnp.where(ic > 0, ic, 1.0) ** p * _arr_kj(t, ea)
        for p in (1.0, 2.0)
        for ea in LIB_CYC_EA
    ]
    fb = [is_cyc * 10.0 * L * _arr_kj(t, ea) for ea in (-30.0, 0.0, 30.0)]
    return jnp.stack(cal + cyc + fb)


N_LIB = len(LIB_EA) + 2 * len(LIB_CYC_EA) + 3
N_CAPLIB = 4


def _cap_library(t, L, M):
    tau = (t - T_REF) / 15.0
    return jnp.stack([tau * 10.0 * L, tau**2 * 10.0 * L, tau * 100.0 * M, 10.0 * L])


# ------------------------------------------------------------------------- models
class Spec:
    def __init__(self, physics=True, correction="none", latents="map", seed=0, clip=False):
        self.physics = physics
        self.correction = correction
        self.latents = latents
        self.seed = seed
        self.clip = clip
        self.n_z = (4 if physics else 1) + (N_E if correction != "none" else 0)

    def key(self):
        return (self.physics, self.correction, self.latents)


def init_globals(spec: Spec, n_enc_in: int):
    key = jax.random.PRNGKey(spec.seed)
    k1, k2, k3 = jax.random.split(key, 3)
    g = {
        "c0": jnp.asarray(0.97),
        "c1": jnp.asarray(0.0),
        "c2": jnp.asarray(0.0),
        "c_rpt": jnp.asarray(1.0),
    }
    if spec.physics:
        g.update(
            {
                "log_ks": jnp.asarray(np.log(1.5e-6)),
                "Ea_s": jnp.asarray(0.76),
                "log_s0": jnp.asarray(np.log(5e-3)),
                "log_kp": jnp.asarray(np.log(1e-4)),
                "Ea_p": jnp.asarray(-0.8),
                "alpha": jnp.asarray(1.0),
                "log_km": jnp.asarray(np.log(1e-5)),
                "Ea_m": jnp.asarray(0.0),
                "beta": jnp.asarray(1.0),
                "w_m": jnp.asarray(0.5),
                "w_r": jnp.asarray(0.5),
            }
        )
    n_in = N_FEAT + N_E
    if spec.correction in ("mlp", "neural"):
        g["net_l"] = mlp_init(k1, [n_in, 16, 16, 1])
        g["net_q"] = mlp_init(k2, [n_in, 16, 16, 1])
    elif spec.correction == "kan":
        g["net_l"] = kan_init(k1, [n_in, 4, 1])
        g["net_q"] = kan_init(k2, [n_in, 4, 1])
    elif spec.correction == "sparse":
        g["lib"] = jnp.full(N_LIB, -8.0)
        g["caplib"] = jnp.zeros(N_CAPLIB)
    if spec.correction in ("mlp", "kan", "neural"):
        g["scale_l"] = jnp.asarray(np.log(1e-4))
        g["scale_q"] = jnp.asarray(np.log(1e-2))
    if spec.latents == "amortized":
        g["enc"] = mlp_init(k3, [n_enc_in, 16, spec.n_z], scale_last=0.1)
    if spec.latents == "sequence":
        k3a, k3b = jax.random.split(k3)
        g["enc_gru"] = gru_init(k3a, 3, SEQ_HIDDEN)
        g["enc"] = mlp_init(k3b, [n_enc_in + SEQ_HIDDEN, 16, spec.n_z], scale_last=0.1)
    return g


def simulate(spec: Spec, g, z, ev):
    """One cell. ``z`` (n_z,), ``ev`` (N_EVENTS, 8). Returns per-event L, dL, q, M."""
    phys = spec.physics
    corr = spec.correction
    zc = z[3] if phys else z[0]
    e = z[-N_E:] if corr != "none" else jnp.zeros(N_E)

    def body(state, x):
        L, s, M, tau_h = state
        t, ic, hours, is_cyc, is_rpt = x[D.EV_T], x[D.EV_I], x[D.EV_H], x[D.EV_CYC], x[D.EV_RPT]
        n_ch = jnp.where(is_rpt > 0, 2.0, is_cyc)
        ics = jnp.where(ic > 0, ic, 1.0)
        dL = jnp.zeros(())
        s_new, M_new = s, M
        if phys:
            rate = jnp.exp(g["log_ks"] + z[0]) * _arr(t, g["Ea_s"])
            s_new = jnp.sqrt(s * s + 2.0 * rate * hours)
            dL = dL + (s_new - s)
            dL = dL + n_ch * jnp.exp(g["log_kp"] + z[1]) * _arr(t, g["Ea_p"]) * ics ** g["alpha"]
            M_new = (
                M
                + (is_cyc + is_rpt)
                * jnp.exp(g["log_km"] + z[2])
                * _arr(t, g["Ea_m"])
                * ics ** g["beta"]
            )
        f = jnp.concatenate([_features(t, ic, L, s, M, tau_h, spec.clip), e])
        if corr in ("mlp", "neural"):
            dL = dL + (is_cyc + is_rpt) * jnp.exp(g["scale_l"]) * jax.nn.softplus(
                mlp_apply(g["net_l"], f)[0]
            )
        elif corr == "kan":
            dL = dL + (is_cyc + is_rpt) * jnp.exp(g["scale_l"]) * jax.nn.softplus(
                kan_apply(g["net_l"], f)[0]
            )
        elif corr == "sparse":
            lib = _library(t, ic, hours, L, is_cyc)
            dL = dL + jnp.exp(e[0]) * jnp.sum(jax.nn.softplus(g["lib"]) * lib) * 1e-4
        L_new = L + dL
        tau = (t - T_REF) / 15.0
        q = g["c0"] + zc + g["c1"] * tau + g["c2"] * tau**2 - L_new
        if phys:
            q = q - g["w_m"] * M_new
        f_new = jnp.concatenate(
            [_features(t, ic, L_new, s_new, M_new, tau_h + hours, spec.clip), e]
        )
        if corr in ("mlp", "neural"):
            q = q + jnp.exp(g["scale_q"]) * mlp_apply(g["net_q"], f_new)[0]
        elif corr == "kan":
            q = q + jnp.exp(g["scale_q"]) * kan_apply(g["net_q"], f_new)[0]
        elif corr == "sparse":
            q = q + 1e-2 * jnp.sum(g["caplib"] * _cap_library(t, L_new, M_new))
        r = g["c_rpt"] + zc - L_new - (g["w_r"] * M_new if phys else 0.0)
        return (L_new, s_new, M_new, tau_h + hours), (L_new, dL, q, r)

    s0 = jnp.exp(g["log_s0"]) if phys else jnp.asarray(0.0)
    init = (jnp.zeros(()), s0, jnp.zeros(()), jnp.zeros(()))
    _, (L, dL, q, r) = jax.lax.scan(body, init, ev)
    return {"L": L, "dL": dL, "q": q, "rpt": r}


def observe(sim):
    """Observed quantities: q (250 cycles), eps (per cycle; dL of next cycle / q), rpt (6)."""
    q = sim["q"][D.CYC_EVENTS]
    dl_next = jnp.concatenate([sim["dL"][D.CYC_EVENTS][1:], jnp.zeros(1)])
    eps = dl_next / q
    return q, eps, sim["rpt"][D.RPT_EVENTS]


# ----------------------------------------------------------------- encoder features
def encoder_features(batch) -> np.ndarray:
    """Early-window summary (B, n): capacity level and slope, inefficiency, RPTs, conditions."""
    q = batch["q"][:, D.EARLY_Q]
    n = D.EARLY_Q.astype(float)
    slope = np.polyfit(n, q.T, 1)[0]
    eps = batch["eps"][:, D.EARLY_EPS]
    return np.stack(
        [
            q[:, -10:].mean(1),
            slope * 50.0,
            eps.mean(1) * 1e3,
            eps[:, -10:].mean(1) * 1e3,
            batch["rpt"][:, 0],
            batch["rpt"][:, 1],
            (batch["rpt"][:, 1] - batch["rpt"][:, 0]) * 10.0,
            (batch["temps"][:, 0] - 25.0) / 15.0,
            batch["rates"][:, 0],
        ],
        axis=1,
    )


def gru_init(key, n_in, hidden):
    k1, k2 = jax.random.split(key)
    return {
        "wx": jax.random.normal(k1, (n_in, 3 * hidden)) / np.sqrt(n_in),
        "wh": jax.random.normal(k2, (hidden, 3 * hidden)) / np.sqrt(hidden),
        "b": jnp.zeros(3 * hidden),
    }


def gru_encode(p, seq):
    """Final hidden state of a GRU over ``seq`` (T, n_in)."""
    hdim = p["wh"].shape[0]

    def cell(h, x):
        gx = x @ p["wx"] + p["b"]
        gh = h @ p["wh"]
        r = jax.nn.sigmoid(gx[:hdim] + gh[:hdim])
        u = jax.nn.sigmoid(gx[hdim : 2 * hdim] + gh[hdim : 2 * hdim])
        c = jnp.tanh(gx[2 * hdim :] + r * gh[2 * hdim :])
        return (1 - u) * c + u * h, None

    return jax.lax.scan(cell, jnp.zeros(hdim), seq)[0]


SEQ_HIDDEN = 16


def early_sequence(batch) -> np.ndarray:
    """Early-cycle sequence (B, 49, 3): capacity relative to its last level, inefficiency (only
    where it does not use cycle 50), and cycle position."""
    q = batch["q"][:, D.EARLY_Q]
    q_ref = q[:, -5:].mean(1, keepdims=True)
    eps = np.zeros_like(q)
    keep = np.isin(D.EARLY_Q, D.EARLY_EPS)
    eps[:, keep] = batch["eps"][:, D.EARLY_Q[keep]]
    pos = np.broadcast_to(D.EARLY_Q / 50.0, q.shape)
    return np.stack([(q - q_ref) * 20.0, eps * 1e3, pos], axis=2)


def latents_from(spec, g, z_free, enc_x, enc_seq=None):
    if spec.latents == "amortized":
        return mlp_apply(g["enc"], enc_x)
    if spec.latents == "sequence":
        h = gru_encode(g["enc_gru"], enc_seq)
        return mlp_apply(g["enc"], jnp.concatenate([enc_x, h]))
    return z_free


# ---------------------------------------------------------------------- objectives
def _data_terms(spec, g, z, ev, q, eps, rpt, mask_q, mask_eps, mask_rpt, sig_eps):
    sim = simulate(spec, g, z, ev)
    qp, ep, rp = observe(sim)
    tq = jnp.sum(mask_q * ((qp - q) / SIGMA_Q) ** 2)
    te = jnp.sum(mask_eps * ((ep - eps) / sig_eps) ** 2) if sig_eps is not None else 0.0
    tr = jnp.sum(mask_rpt * ((rp - rpt) / SIGMA_Q) ** 2)
    return 0.5 * (tq + te + tr)


def full_masks():
    mq = np.ones(D.N_CYCLES)
    mq[D.FIRST_OF_SEG] = 0.0
    me = np.zeros(D.N_CYCLES)
    me[D.EPS_CYCLES] = 1.0
    return mq, me, np.ones(6)


def early_masks():
    mq = np.zeros(D.N_CYCLES)
    mq[D.EARLY_Q] = 1.0
    me = np.zeros(D.N_CYCLES)
    me[D.EARLY_EPS] = 1.0
    mr = np.zeros(6)
    mr[D.EARLY_RPT] = 1.0
    return mq, me, mr


Z_PRIOR_SD = 0.5
ZC_PRIOR_SD = 0.02


def z_prior_sd(spec):
    sd = np.full(spec.n_z, Z_PRIOR_SD)
    sd[3 if spec.physics else 0] = ZC_PRIOR_SD
    if spec.correction != "none":
        sd[-N_E:] = 1.0
    return sd


def penalty(spec, g, l1, enc_l2=0.0):
    p = 0.0
    if enc_l2:
        enc = [g[k] for k in ("enc", "enc_gru") if k in g]
        p = p + enc_l2 * sum(jnp.sum(x**2) for x in jax.tree_util.tree_leaves(enc))
    if spec.correction == "sparse":
        p = p + l1 * (jnp.sum(jax.nn.softplus(g["lib"])) + jnp.sum(jnp.abs(g["caplib"])))
    if spec.correction in ("mlp", "kan", "neural"):
        leaves = [x for x in jax.tree_util.tree_leaves((g["net_l"], g["net_q"]))]
        p = p + l1 * sum(jnp.sum(x**2) for x in leaves)
    return p


@functools.lru_cache(maxsize=32)
def _train_fns(spec_key, sig_eps, l1, enc_l2=0.0):
    spec = Spec(*spec_key)
    mq, me, mr = full_masks()
    sd = z_prior_sd(spec)

    def loss(params, batch):
        g, zf = params
        z = jax.vmap(lambda zz, x, sq: latents_from(spec, g, zz, x, sq))(
            zf, batch["enc"], batch["enc_seq"]
        )
        d = jax.vmap(
            lambda zz, ev, q, e, r: _data_terms(spec, g, zz, ev, q, e, r, mq, me, mr, sig_eps)
        )(z, batch["events"], batch["q"], batch["eps"], batch["rpt"])
        prior = 0.5 * jnp.sum((z / sd) ** 2)
        n = batch["q"].shape[0]
        return (jnp.sum(d) + prior) / n + penalty(spec, g, l1, enc_l2)

    return jax.jit(jax.value_and_grad(loss)), jax.jit(loss)


def fit_fleet(
    spec: Spec,
    batch: dict,
    *,
    steps=3000,
    lr=1e-2,
    sig_eps=None,
    l1=0.0,
    val=None,
    eval_every=250,
    init=None,
    enc_l2=0.0,
    ema=0.0,
):
    """Joint fit of global parameters and per-cell latents (or encoder) on full trajectories.
    ``val``: optional (batch, forecast_fn) for checkpoint selection on validation RMSE."""
    n = batch["q"].shape[0]
    g = init if init is not None else init_globals(spec, batch["enc"].shape[1])
    params = (g, jnp.zeros((n, spec.n_z)))
    grad_fn, _ = _train_fns((*spec.key(), spec.seed, spec.clip), sig_eps, l1, enc_l2)
    sched = optax.cosine_decay_schedule(lr, steps, alpha=0.05)
    tx = optax.chain(optax.clip_by_global_norm(100.0), optax.adam(sched))
    st = tx.init(params)
    jb = {k: jnp.asarray(v) for k, v in batch.items()}

    @jax.jit
    def step(params, st, avg):
        val_, grads = grad_fn(params, jb)
        upd, st = tx.update(grads, st, params)
        params = optax.apply_updates(params, upd)
        avg = jax.tree_util.tree_map(lambda a, p: ema * a + (1.0 - ema) * p, avg, params)
        return params, st, avg, val_

    # ``ema`` > 0: checkpoints are taken from an exponential moving average of the parameters.
    avg = params
    best, best_score, history = params, np.inf, []
    for i in range(steps):
        params, st, avg, lv = step(params, st, avg)
        if (i + 1) % eval_every == 0 or i == steps - 1:
            cand = avg if ema else params
            score = float(lv)
            if val is not None:
                score = float(np.mean(val(cand)))
            history.append((i + 1, float(lv), score))
            if np.isfinite(score) and score < best_score:
                best, best_score = cand, score
    return best, history


# ----------------------------------------------------------------------- inference
@functools.lru_cache(maxsize=32)
def _map_fns(spec_key, sig_eps):
    import optimistix as optx

    spec = Spec(*spec_key)
    mq, me, mr = early_masks()

    def residuals(z, args):
        g, ev, q, eps, rpt, mu, sd = args
        sim = simulate(spec, g, z, ev)
        qp, ep, rp = observe(sim)
        parts = [
            jnp.sqrt(mq) * (qp - q) / SIGMA_Q,
            jnp.sqrt(mr) * (rp - rpt) / SIGMA_Q,
            (z - mu) / sd,
        ]
        if sig_eps is not None:
            parts.insert(1, jnp.sqrt(me) * (ep - eps) / sig_eps)
        return jnp.concatenate(parts)

    def solve(z0, args):
        sol = optx.least_squares(
            residuals,
            optx.LevenbergMarquardt(rtol=1e-8, atol=1e-8),
            z0,
            args=args,
            max_steps=200,
            throw=False,
        )
        return sol.value

    return jax.jit(jax.vmap(solve, in_axes=(0, (None, 0, 0, 0, 0, None, None))))


def infer_latents(spec, params, batch, mu, sd, sig_eps=None):
    g, _ = params
    if spec.latents in ("amortized", "sequence"):
        return np.asarray(
            jax.vmap(lambda x, sq: latents_from(spec, g, None, x, sq))(
                jnp.asarray(batch["enc"]), jnp.asarray(batch["enc_seq"])
            )
        )
    solve = _map_fns((*spec.key(), spec.seed, spec.clip), sig_eps)
    z0 = jnp.broadcast_to(jnp.asarray(mu), (batch["q"].shape[0], spec.n_z))
    args = (
        g,
        jnp.asarray(batch["events"]),
        jnp.asarray(batch["q"]),
        jnp.asarray(batch["eps"]),
        jnp.asarray(batch["rpt"]),
        jnp.asarray(mu),
        jnp.asarray(sd),
    )
    return np.asarray(solve(z0, args))


def predict(spec, params, z, batch):
    g, _ = params
    sims = jax.vmap(lambda zz, ev: observe(simulate(spec, g, zz, ev)))(
        jnp.asarray(z), jnp.asarray(batch["events"])
    )
    return np.asarray(sims[0]), np.asarray(sims[2])


def empirical_prior(spec, params):
    """Mean and sd of the fitted training latents (map) - the prior used at test time."""
    _, zf = params
    zf = np.asarray(zf)
    mu = zf.mean(0)
    sd = np.maximum(zf.std(0), 0.25 * z_prior_sd(spec))
    return mu, sd


def forecast(spec, params, batch, sig_eps=None, prior=None):
    """Forecast cells from their early window. Returns (q_pred (B, 250), rpt_pred (B, 6), z)."""
    if spec.latents in ("amortized", "sequence"):
        z = infer_latents(spec, params, batch, None, None)
    else:
        mu, sd = prior if prior is not None else empirical_prior(spec, params)
        z = infer_latents(spec, params, batch, mu, sd, sig_eps)
    q, r = predict(spec, params, z, batch)
    return q, r, z
