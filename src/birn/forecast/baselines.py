"""Non-fleet-physics forecasters for forecast-v1.

* ``curve_forecast``: classical per-cell empirical fit ``q = a + b sqrt(n + 1) + c n`` on the
  early window, extrapolated without any knowledge of the future protocol.
* Gradient-boosted trees (``gbt_*``): direct multi-horizon regression from early-window
  features and cumulative future-protocol features (Arrhenius-weighted time, cold charging
  throughput, ...) to the capacity change. Optionally on the residual of a physics forecast
  (stacked hybrid).
* ``GRUSeq2Seq``: encoder GRU over the early cycles, decoder GRU driven by the future
  protocol (black-box sequence model).
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from sklearn.ensemble import HistGradientBoostingRegressor

from birn.forecast import data as D

R_KJ = 8.314462618e-3
GBT_EA = (-60.0, -30.0, 0.0, 30.0, 60.0)


# ---------------------------------------------------------------------- curve fit
def curve_forecast(batch):
    n = D.EARLY_Q.astype(float)
    design = np.stack([np.ones_like(n), np.sqrt(n + 1.0), n], axis=1)
    coef, *_ = np.linalg.lstsq(design, batch["q"][:, D.EARLY_Q].T, rcond=None)
    allc = np.arange(D.N_CYCLES, dtype=float)
    q = (np.stack([np.ones_like(allc), np.sqrt(allc + 1.0), allc], 1) @ coef).T
    # RPT k sits after cycle 50 k - 1: shift the measured RPT1 by the fitted decline
    rpt = np.zeros_like(batch["rpt"])
    rpt[:, :2] = batch["rpt"][:, :2]
    for k in range(2, 6):
        rpt[:, k] = batch["rpt"][:, 1] + q[:, 50 * k - 1] - q[:, 49]
    return q, rpt


# --------------------------------------------------------------------------- GBT
def _protocol_features(temps, rates):
    """Cumulative future-protocol features at every cycle (from cycle 50) and every RPT."""
    ev = D.events(temps, rates)
    t, ic, h = ev[:, D.EV_T], ev[:, D.EV_I], ev[:, D.EV_H]
    start = D.EARLY_EVENTS  # first event after RPT1
    acc = np.zeros((ev.shape[0], len(GBT_EA) + 4))
    for k, ea in enumerate(GBT_EA):
        a = np.exp(-ea / R_KJ * (1.0 / t - 1.0 / 298.15)) * h
        a[:start] = 0.0
        acc[:, k] = np.cumsum(a) / 100.0
    cyc = ev[:, D.EV_CYC] > 0
    after = np.arange(ev.shape[0]) >= start
    acc[:, len(GBT_EA)] = np.cumsum(cyc & after) / 50.0
    cold = cyc & after & (t < 288.15)
    acc[:, len(GBT_EA) + 1] = np.cumsum(cold * ic) / 50.0
    acc[:, len(GBT_EA) + 2] = (
        np.cumsum(cyc * after * ic**2 * np.exp(30.0 / R_KJ * (1.0 / t - 1.0 / 298.15))) / 50.0
    )
    acc[:, len(GBT_EA) + 3] = np.cumsum(h * after) / 1000.0
    return ev, acc


def gbt_rows(batch, enc_raw, extra=None):
    """Rows (one per target cycle and target RPT): features, targets, cell index, kind."""
    feats, ys, cell, kind, pos = [], [], [], [], []
    for b in range(batch["q"].shape[0]):
        ev, acc = _protocol_features(batch["temps"][b], batch["rates"][b])
        q_ref = batch["q"][b, D.EARLY_Q][-5:].mean()
        static = np.concatenate([enc_raw[b], [q_ref]])
        for n in D.TARGET_Q:
            e = D.CYC_EVENTS[n]
            row = [
                n / 250.0,
                (ev[e, D.EV_T] - 298.15) / 15.0,
                ev[e, D.EV_I],
                0.0,
                ((n % 50) / 50.0),
            ]
            x = np.concatenate([static, row, acc[e]])
            if extra is not None:
                x = np.concatenate([x, extra[b]["q"][n]])
            feats.append(x)
            ys.append(batch["q"][b, n] - q_ref)
            cell.append(b)
            kind.append(0)
            pos.append(n)
        for k in D.TARGET_RPT:
            e = D.RPT_EVENTS[k]
            row = [(50 * k) / 250.0, 0.0, 0.3, 1.0, 1.0]
            x = np.concatenate([static, row, acc[e]])
            if extra is not None:
                x = np.concatenate([x, extra[b]["rpt"][k]])
            feats.append(x)
            ys.append(batch["rpt"][b, k] - batch["rpt"][b, 1])
            cell.append(b)
            kind.append(1)
            pos.append(k)
    return (np.array(feats), np.array(ys), np.array(cell), np.array(kind), np.array(pos))


def gbt_fit(x, y, *, learning_rate=0.05, max_leaf_nodes=15, l2=1.0, max_iter=600, seed=0):
    m = HistGradientBoostingRegressor(
        learning_rate=learning_rate,
        max_leaf_nodes=max_leaf_nodes,
        l2_regularization=l2,
        max_iter=max_iter,
        random_state=seed,
        early_stopping=False,
    )
    return m.fit(x, y)


def gbt_assemble(batch, pred, cell, kind, pos, base_q=None, base_rpt=None):
    """Turn row predictions into (q (B, 250), rpt (B, 6)) arrays (only target positions set
    meaningfully; others copied from the base or the observations)."""
    nb = batch["q"].shape[0]
    q = np.array(base_q) if base_q is not None else np.tile(np.nan, (nb, D.N_CYCLES))
    r = np.array(base_rpt) if base_rpt is not None else np.array(batch["rpt"], dtype=float)
    for p, b, k, i in zip(pred, cell, kind, pos, strict=True):
        if k == 0:
            ref = batch["q"][b, D.EARLY_Q][-5:].mean() if base_q is None else base_q[b, i]
            q[b, i] = ref + p
        else:
            ref = batch["rpt"][b, 1] if base_rpt is None else base_rpt[b, i]
            r[b, i] = ref + p
    return q, r


# --------------------------------------------------------------------------- GRU
class GRUSeq2Seq(eqx.Module):
    init_mlp: eqx.nn.MLP
    enc: eqx.nn.GRUCell
    dec: eqx.nn.GRUCell
    head: eqx.nn.Linear

    def __init__(self, n_static, hidden, key):
        k1, k2, k3, k4 = jax.random.split(key, 4)
        self.init_mlp = eqx.nn.MLP(n_static, hidden, hidden, 1, activation=jnp.tanh, key=k1)
        self.enc = eqx.nn.GRUCell(4, hidden, key=k2)
        self.dec = eqx.nn.GRUCell(5, hidden, key=k3)
        self.head = eqx.nn.Linear(hidden, 1, key=k4)

    def __call__(self, static, early_seq, future_seq):
        h = jnp.tanh(self.init_mlp(static))
        h = jax.lax.scan(lambda h, x: (self.enc(x, h), None), h, early_seq)[0]

        def step(h, x):
            h = self.dec(x, h)
            return h, self.head(h)[0]

        return jax.lax.scan(step, h, future_seq)[1] * 0.05


def gru_inputs(batch, enc_std):
    """Static (standardised early features), early sequence (49, 4), future events (208, 5)."""
    q_ref = batch["q"][:, D.EARLY_Q][:, -5:].mean(1)
    eps = np.zeros((batch["q"].shape[0], len(D.EARLY_Q)))  # no inefficiency that uses cycle 50
    keep = np.isin(D.EARLY_Q, D.EARLY_EPS)
    eps[:, keep] = batch["eps"][:, D.EARLY_Q[keep]]
    early = np.stack(
        [
            (batch["q"][:, D.EARLY_Q] - q_ref[:, None]) * 20.0,
            eps * 1e3,
            np.repeat(((batch["temps"][:, :1] - 25.0) / 15.0), len(D.EARLY_Q), 1),
            np.repeat(batch["rates"][:, :1], len(D.EARLY_Q), 1),
        ],
        axis=2,
    )
    ev = batch["events"][:, D.EARLY_EVENTS :]
    fut = np.stack(
        [
            (ev[..., D.EV_T] - 298.15) / 15.0,
            ev[..., D.EV_I],
            ev[..., D.EV_CYC],
            ev[..., D.EV_RPT],
            ev[..., D.EV_FIRST],
        ],
        axis=2,
    )
    return enc_std, early, fut, q_ref


FUT_CYC = D.CYC_EVENTS[D.CYC_EVENTS >= D.EARLY_EVENTS] - D.EARLY_EVENTS
FUT_RPT = D.RPT_EVENTS[D.RPT_EVENTS >= D.EARLY_EVENTS] - D.EARLY_EVENTS


def gru_predict(model, inputs, batch):
    static, early, fut, q_ref = inputs
    out = np.asarray(jax.vmap(model)(jnp.asarray(static), jnp.asarray(early), jnp.asarray(fut)))
    q = np.tile(np.nan, (out.shape[0], D.N_CYCLES))
    q[:, D.EARLY_CYCLES :] = q_ref[:, None] + out[:, FUT_CYC]
    r = np.array(batch["rpt"], dtype=float)
    r[:, 2:] = batch["rpt"][:, 1:2] + out[:, FUT_RPT[:4]]
    return q, r


def gru_train(
    train_inputs,
    train_batch,
    val_inputs,
    val_batch,
    *,
    hidden=32,
    lr=3e-3,
    steps=3000,
    wd=1e-4,
    seed=0,
    eval_every=100,
):
    static, early, fut, q_ref = train_inputs
    model = GRUSeq2Seq(static.shape[1], hidden, jax.random.PRNGKey(seed))
    target_q = train_batch["q"][:, D.EARLY_CYCLES :] - q_ref[:, None]
    mask_q = (~D.FIRST_OF_SEG[D.EARLY_CYCLES :]).astype(float)
    target_r = train_batch["rpt"][:, 2:] - train_batch["rpt"][:, 1:2]
    tx = optax.adamw(lr, weight_decay=wd)
    params, static_part = eqx.partition(model, eqx.is_array)
    opt = tx.init(params)
    arrays = [jnp.asarray(a) for a in (static, early, fut, target_q, target_r)]

    @jax.jit
    def step(params, opt):
        def loss(p):
            m = eqx.combine(p, static_part)
            out = jax.vmap(m)(arrays[0], arrays[1], arrays[2])
            lq = jnp.mean(mask_q * (out[:, FUT_CYC] - arrays[3]) ** 2)
            lr_ = jnp.mean((out[:, FUT_RPT[:4]] - arrays[4]) ** 2)
            return (lq + 0.1 * lr_) * 1e4

        v, g = jax.value_and_grad(loss)(params)
        u, opt = tx.update(g, opt, params)
        return optax.apply_updates(params, u), opt, v

    best, best_score = params, np.inf
    for i in range(steps):
        params, opt, _ = step(params, opt)
        if (i + 1) % eval_every == 0:
            m = eqx.combine(params, static_part)
            q, _ = gru_predict(m, val_inputs, val_batch)
            score = float(np.mean(D.forecast_errors(q, val_batch["q_true"])["rmse"]))
            if np.isfinite(score) and score < best_score:
                best, best_score = params, score
    return eqx.combine(best, static_part), best_score
