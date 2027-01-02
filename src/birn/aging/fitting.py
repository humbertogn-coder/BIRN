"""Training, context fitting and evaluation for the ageing study (shared by all models).

Loss (identical for every model): mean over cells and cycles of
``((Q_hat - Q) / S_Q)^2 / 2 + ((eps_hat - eps) / S_EPS)^2 / 2`` with fixed scales equal to
the medium noise level, plus, for latent models, a standard-normal prior on the per-cell
latents and, for the PINN, the mean squared normalised physics residual (weight 1).

A new cell is predicted from its conditions and its first ``K`` (context) cycles:
latent models fit ``z`` on the context (MAP, Adam, fixed number of steps) with an
empirical-Bayes prior ``z_j ~ N(0, sd_j^2)``, where ``sd_j`` is the root mean square of the
model's own fitted training latents (floored at ``PRIOR_SD_FLOOR``; ``1`` when fewer than
``PRIOR_MIN_CELLS`` training cells are available), the PINN also
adapts its network to the cell (data on the context + physics residual over the whole
horizon), sequence models read the context as inputs. Forecasts are scored on cycles
``K+1..N`` against the noise-free truth.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import optax

from birn.aging.generator import S0

__all__ = [
    "S_EPS",
    "S_Q",
    "CellData",
    "FitConfig",
    "clip_predictions",
    "evaluate",
    "forecast",
    "latent_prior_sd",
    "train",
]

S_Q = 3e-3
S_EPS = 1e-4
PRIOR_SD_FLOOR = 0.05
PRIOR_MIN_CELLS = 3
CLIP_CAPACITY = (0.0, 1.2)
CLIP_INEFFICIENCY = (-0.01, 0.1)
_CACHE: dict = {}


def latent_prior_sd(params: dict) -> np.ndarray | None:
    """Empirical-Bayes prior scale of the per-cell latents (see module docstring)."""
    if "z" not in params:
        return None
    z = np.asarray(params["z"])
    if z.shape[0] < PRIOR_MIN_CELLS:
        return np.ones(z.shape[1])
    return np.maximum(np.sqrt(np.mean(z**2, axis=0)), PRIOR_SD_FLOOR)


@dataclass(frozen=True)
class CellData:
    cond: np.ndarray  # (C, 3): T [K], I_c, I_d
    q: np.ndarray  # (C, N) observed capacity
    eps: np.ndarray  # (C, N) observed 1 - CE

    @property
    def n_cells(self):
        return self.cond.shape[0]

    @property
    def n_cycles(self):
        return self.q.shape[1]

    def subset(self, idx):
        return CellData(self.cond[idx], self.q[idx], self.eps[idx])


@dataclass(frozen=True)
class FitConfig:
    steps: int = 2000
    learning_rate: float = 1e-2
    batch_size: int = 16
    eval_every: int = 250
    n_starts: int = 1
    screen_steps: int = 0
    clip_norm: float = 1.0
    context: int = 60
    context_steps: int = 300
    context_lr: float = 0.05
    pinn_adapt_steps: int = 400
    pinn_adapt_lr: float = 1e-3
    pinn_weight: float = 1.0
    optimizer: str = "adam"  # "adam" (mini-batches) or "lbfgs" (full batch)


def _cached(key, builder):
    if key not in _CACHE:
        _CACHE[key] = builder()
    return _CACHE[key]


def _data_term(pred, q, eps):
    return 0.5 * (((pred["Q"] - q) / S_Q) ** 2 + ((pred["eps"] - eps) / S_EPS) ** 2)


# ================================================================================ training
def _loss_builder(model, n_cycles):
    if model.kind == "sequence":

        def loss(params, cond, q, eps, mask):
            obs = jnp.stack([q, eps], axis=-1)
            pred = jax.vmap(model.predict, in_axes=(None, 0, 0, None))(
                params["theta"], cond, obs, mask
            )
            return jnp.mean(_data_term(pred, q, eps))

        return loss

    def loss(params, idx, cond, q, eps, mask):
        del mask
        z = params["z"][idx]
        pred = jax.vmap(model.simulate, in_axes=(None, 0, 0, None))(
            params["theta"], z, cond, n_cycles
        )
        value = jnp.mean(_data_term(pred, q, eps))
        value = value + jnp.sum(z**2) / (2.0 * idx.shape[0] * n_cycles)
        if model.name == "pinn":
            res = jax.vmap(model.residuals, in_axes=(None, 0, 0, None))(
                params["theta"], z, cond, n_cycles
            )
            value = value + 0.5 * jnp.mean(res**2)
        return value

    return loss


def _step_builder(model, n_cycles, optimizer):
    loss = _loss_builder(model, n_cycles)

    if model.kind == "sequence":

        @jax.jit
        def step(params, opt_state, idx, cond, q, eps, mask):
            value, grads = jax.value_and_grad(loss)(params, cond, q, eps, mask)
            updates, opt_state = optimizer.update(grads, opt_state, params)
            return optax.apply_updates(params, updates), opt_state, value

        return step

    @jax.jit
    def step(params, opt_state, idx, cond, q, eps, mask):
        value, grads = jax.value_and_grad(loss)(params, idx, cond, q, eps, mask)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, value

    return step


def _lbfgs_builder(model, n_cycles):
    loss = _loss_builder(model, n_cycles)
    optimizer = optax.lbfgs()

    def objective(params, idx, cond, q, eps, mask):
        return loss(params, idx, cond, q, eps, mask)

    @jax.jit
    def step(params, opt_state, idx, cond, q, eps, mask):
        def fn(p):
            return objective(p, idx, cond, q, eps, mask)

        value, grads = optax.value_and_grad_from_state(fn)(params, state=opt_state)
        updates, opt_state = optimizer.update(
            grads, opt_state, params, value=value, grad=grads, value_fn=fn
        )
        return optax.apply_updates(params, updates), opt_state, value

    return optimizer, step


def train(model, data: CellData, val: CellData, val_truth: np.ndarray, cfg: FitConfig, seed: int):
    """Fit ``model`` on ``data``; keep the parameters with the best validation forecast.

    ``val_truth`` is the noise-free validation capacity ``(C_val, N)``. Returns
    ``(params, info)``. ``cfg.optimizer = "lbfgs"`` uses full-batch L-BFGS (``cfg.steps``
    iterations; for the closed-form physical models), ``"adam"`` mini-batch Adam.
    """
    from birn.aging.models import training_stats

    n_cycles = data.n_cycles
    stats = training_stats(data.cond, data.q, data.eps)
    rng = np.random.default_rng(seed)
    key = jax.random.PRNGKey(seed)
    batch = min(cfg.batch_size, data.n_cells)
    mask = (np.arange(n_cycles) < cfg.context).astype(float)
    if cfg.optimizer == "lbfgs":
        if model.kind != "latent":
            raise ValueError("L-BFGS is used for the closed-form latent models only")
        batch = data.n_cells
        optimizer, step = _cached(
            (model.name, "lbfgs", n_cycles, batch), lambda: _lbfgs_builder(model, n_cycles)
        )
    elif cfg.optimizer == "adam":
        optimizer = optax.chain(
            optax.clip_by_global_norm(cfg.clip_norm), optax.adam(cfg.learning_rate)
        )
        step = _cached(
            (model.name, "step", n_cycles, cfg.learning_rate, cfg.clip_norm),
            lambda: _step_builder(model, n_cycles, optimizer),
        )
    else:
        raise ValueError(f"unknown optimizer {cfg.optimizer!r}")
    cond_all = jnp.asarray(data.cond)
    q_all, eps_all = jnp.asarray(data.q), jnp.asarray(data.eps)
    mask_j = jnp.asarray(mask)

    def batches():
        if batch == data.n_cells and cfg.optimizer == "lbfgs":
            while True:
                yield np.arange(data.n_cells)
        while True:
            for chunk in np.array_split(
                rng.permutation(data.n_cells), max(1, data.n_cells // batch)
            ):
                yield chunk[:batch] if len(chunk) >= batch else np.resize(chunk, batch)

    stream = batches()

    def run(params, opt_state, n_steps, history, best, offset):
        for i in range(n_steps):
            idx = jnp.asarray(next(stream))
            params, opt_state, value = step(
                params, opt_state, idx, cond_all[idx], q_all[idx], eps_all[idx], mask_j
            )
            done = offset + i + 1
            if done % cfg.eval_every == 0 or i == n_steps - 1:
                val_score = validation_score(model, params, val, val_truth, cfg)
                history.append((done, float(value), val_score))
                if np.isfinite(val_score) and (best is None or val_score < best[0]):
                    best = (val_score, done, jax.tree_util.tree_map(lambda x: x, params))
        return params, opt_state, best

    t0 = time.perf_counter()
    compile_t = None
    candidates = []
    n_starts = max(1, cfg.n_starts)
    screen = cfg.screen_steps if n_starts > 1 else 0
    for start in range(n_starts):
        key, sub = jax.random.split(key)
        theta = model.init(sub, stats, perturb=start > 0)
        params = {"theta": theta}
        if model.kind == "latent":
            params["z"] = jnp.zeros((data.n_cells, model.latent_dim))
        opt_state = optimizer.init(params)
        if compile_t is None:
            tc = time.perf_counter()
            idx = jnp.asarray(next(stream))
            jax.block_until_ready(
                step(params, opt_state, idx, cond_all[idx], q_all[idx], eps_all[idx], mask_j)
            )
            compile_t = time.perf_counter() - tc
        history = []
        n = screen if screen > 0 else cfg.steps
        params, opt_state, best = run(params, opt_state, n, history, None, 0)
        candidates.append((best, params, opt_state, history))
        if screen == 0:
            break
    ranked = sorted(candidates, key=lambda c: np.inf if c[0] is None else c[0][0])
    best, params, opt_state, history = ranked[0]
    chosen_start = candidates.index(ranked[0])
    if screen > 0:
        remaining = cfg.steps - n_starts * screen
        params, opt_state, best = run(params, opt_state, remaining, history, best, screen)
    wall = time.perf_counter() - t0
    if best is None:
        return params, {
            "failed": True,
            "wall_time_s": wall,
            "compile_time_s": compile_t,
            "history": history,
        }
    return best[2], {
        "failed": False,
        "best_validation": best[0],
        "best_step": best[1],
        "chosen_start": chosen_start,
        "wall_time_s": wall,
        "compile_time_s": compile_t,
        "history": history,
        "stats": stats,
    }


# ===================================================================== context and forecast
def _context_fit_builder(model, context, n_cycles, cfg):
    optimizer = optax.adam(cfg.context_lr)

    def objective(z, theta, cond, q, eps, prior_sd):
        pred = jax.vmap(model.simulate, in_axes=(None, 0, 0, None))(theta, z, cond, context)
        data = jnp.sum(_data_term(pred, q[:, :context], eps[:, :context]))
        return data + 0.5 * jnp.sum((z / prior_sd) ** 2)

    @jax.jit
    def fit(theta, cond, q, eps, prior_sd):
        z = jnp.zeros((cond.shape[0], model.latent_dim))

        def body(carry, _):
            z, state = carry
            grads = jax.grad(objective)(z, theta, cond, q, eps, prior_sd)
            updates, state = optimizer.update(grads, state, z)
            return (optax.apply_updates(z, updates), state), None

        (z, _), _ = jax.lax.scan(body, (z, optimizer.init(z)), None, length=cfg.context_steps)
        pred = jax.vmap(model.simulate, in_axes=(None, 0, 0, None))(theta, z, cond, n_cycles)
        return z, pred

    return fit


def _pinn_adapt_builder(model, context, n_cycles, cfg):
    optimizer = optax.multi_transform(
        {"net": optax.adam(cfg.pinn_adapt_lr), "z": optax.adam(cfg.context_lr)},
        {"net": "net", "z": "z"},
    )

    def objective(local, mech, cond, q, eps, prior_sd):
        th = {"mech": mech, "net": local["net"]}
        pred = model.simulate(th, local["z"], cond, n_cycles)
        data = jnp.sum(
            _data_term(
                {"Q": pred["Q"][:context], "eps": pred["eps"][:context]}, q[:context], eps[:context]
            )
        )
        res = model.residuals(th, local["z"], cond, n_cycles)
        prior = 0.5 * jnp.sum((local["z"] / prior_sd) ** 2)
        return data + 0.5 * cfg.pinn_weight * jnp.sum(res**2) + prior

    @jax.jit
    def fit(theta, cond, q, eps, prior_sd):
        n = cond.shape[0]
        local = {
            "net": jax.tree_util.tree_map(
                lambda x: jnp.broadcast_to(x, (n, *x.shape)), theta["net"]
            ),
            "z": jnp.zeros((n, model.latent_dim)),
        }
        grad_fn = jax.vmap(jax.grad(objective), in_axes=(0, None, 0, 0, 0, None))

        def body(carry, _):
            local, state = carry
            grads = grad_fn(local, theta["mech"], cond, q, eps, prior_sd)
            updates, state = optimizer.update(grads, state, local)
            return (optax.apply_updates(local, updates), state), None

        (local, _), _ = jax.lax.scan(
            body, (local, optimizer.init(local)), None, length=cfg.pinn_adapt_steps
        )
        pred = jax.vmap(
            lambda lc, c: model.simulate(
                {"mech": theta["mech"], "net": lc["net"]}, lc["z"], c, n_cycles
            )
        )(local, cond)
        return local["z"], pred

    return fit


def forecast(model, params, cells: CellData, cfg: FitConfig, prior_sd=None):
    """Predictions ``dict`` of arrays ``(C, N)`` and fitted latents (or ``None``).

    ``prior_sd`` overrides the empirical-Bayes prior scale (used only for the oracle)."""
    n_cycles = cells.n_cycles
    cond = jnp.asarray(cells.cond)
    q, eps = jnp.asarray(cells.q), jnp.asarray(cells.eps)
    if model.kind == "sequence":
        mask = jnp.asarray((np.arange(n_cycles) < cfg.context).astype(float))
        fn = _cached(
            (model.name, "seq_predict", n_cycles),
            lambda: jax.jit(jax.vmap(model.predict, in_axes=(None, 0, 0, None))),
        )
        obs = jnp.stack([q, eps], axis=-1) * mask[None, :, None]
        pred = fn(params["theta"], cond, obs, mask)
        return {k: np.asarray(v) for k, v in pred.items()}, None
    builder = _pinn_adapt_builder if model.name == "pinn" else _context_fit_builder
    fn = _cached(
        (model.name, "context", cfg.context, n_cycles, cfg.context_steps, cfg.pinn_adapt_steps),
        lambda: builder(model, cfg.context, n_cycles, cfg),
    )
    q_ctx = q * jnp.asarray((np.arange(n_cycles) < cfg.context).astype(float))[None, :]
    eps_ctx = eps * jnp.asarray((np.arange(n_cycles) < cfg.context).astype(float))[None, :]
    if prior_sd is None:
        prior_sd = latent_prior_sd(params)
    z, pred = fn(params["theta"], cond, q_ctx, eps_ctx, jnp.asarray(prior_sd, dtype=float))
    return {k: np.asarray(v) for k, v in pred.items()}, np.asarray(z)


def clip_predictions(pred: dict) -> tuple[dict, int]:
    """Clip to a physically plausible range before scoring; returns the number clipped."""
    raw_q = np.asarray(pred["Q"])
    q = np.nan_to_num(raw_q, nan=CLIP_CAPACITY[0], posinf=CLIP_CAPACITY[1], neginf=CLIP_CAPACITY[0])
    e = np.nan_to_num(
        np.asarray(pred["eps"]),
        nan=CLIP_INEFFICIENCY[1],
        posinf=CLIP_INEFFICIENCY[1],
        neginf=CLIP_INEFFICIENCY[0],
    )
    clipped = int(
        np.sum((q < CLIP_CAPACITY[0]) | (q > CLIP_CAPACITY[1])) + np.sum(~np.isfinite(raw_q))
    )
    out = dict(pred)
    out["Q"] = np.clip(q, *CLIP_CAPACITY)
    out["eps"] = np.clip(e, *CLIP_INEFFICIENCY)
    return out, clipped


def validation_score(model, params, val: CellData, val_truth: np.ndarray, cfg: FitConfig):
    pred, _ = forecast(model, params, val, cfg)
    pred, _ = clip_predictions(pred)
    err = pred["Q"][:, cfg.context :] - val_truth[:, cfg.context :]
    value = float(np.mean(np.sqrt(np.mean(err**2, axis=1))) * 100.0)
    return value if np.isfinite(value) else np.inf


def evaluate(pred: dict, truth, context: int, z: np.ndarray | None = None) -> dict:
    """Forecast and mechanism metrics against the noise-free truth (``generator.CellSet``)."""
    k = context
    finite = bool(np.all(np.isfinite(pred["Q"])) and np.all(np.isfinite(pred["eps"])))
    pred, n_clipped = clip_predictions(pred)
    q_err = pred["Q"][:, k:] - truth.capacity[:, k:]
    e_err = pred["eps"][:, k:] - truth.inefficiency[:, k:]
    per_cell = np.sqrt(np.mean(q_err**2, axis=1)) * 100.0
    out = {
        "capacity_rmse_pp": float(np.mean(per_cell)),
        "capacity_rmse_pp_per_cell": per_cell.tolist(),
        "capacity_end_abs_pp": float(np.mean(np.abs(q_err[:, -1])) * 100.0),
        "inefficiency_rmse_ppm": float(np.mean(np.sqrt(np.mean(e_err**2, axis=1))) * 1e6),
        "finite": finite,
        "n_clipped_capacity": n_clipped,
    }
    if "sei" in pred:
        true = truth.contributions()
        sei_hat = pred["sei"][:, -1] - S0
        dead_hat = pred["dead"][:, -1]
        share_hat = sei_hat / np.maximum(sei_hat + dead_hat, 1e-12)
        share = true["lli_sei"] / (true["lli_sei"] + true["lli_plating"])
        ox_hat = pred["ox"].sum(axis=1)
        out.update(
            sei_share_abs_error=float(np.mean(np.abs(share_hat - share))),
            sei_share_true_mean=float(np.mean(share)),
            sei_share_pred_mean=float(np.mean(share_hat)),
            oxidation_total_rel_error=float(
                np.mean(np.abs(ox_hat - true["oxidation_total"]) / true["oxidation_total"])
            ),
            lli_sei_abs_error_pp=float(np.mean(np.abs(sei_hat - true["lli_sei"])) * 100.0),
            lli_plating_abs_error_pp=float(np.mean(np.abs(dead_hat - true["lli_plating"])) * 100.0),
        )
    if z is not None:
        log_m = np.log(truth.conditions.multipliers)
        out["latent_mean"] = z.mean(axis=0).tolist()
        corr = []
        for j in range(min(z.shape[1], 3)):
            if np.std(z[:, j]) > 0 and np.std(log_m[:, j]) > 0:
                corr.append(float(np.corrcoef(z[:, j], log_m[:, j])[0, 1]))
            else:
                corr.append(float("nan"))
        out["latent_correlation"] = corr
        shifted = truth.extra.get("shifted_mechanism")
        if shifted is not None and np.any(shifted >= 0):
            out["latent_mean_by_shift"] = {
                int(m): z[shifted == m].mean(axis=0).tolist() for m in np.unique(shifted) if m >= 0
            }
    return out
