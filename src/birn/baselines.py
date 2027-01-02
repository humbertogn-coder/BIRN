"""Reference models for comparisons (master spec §7.2), including Neural ODE baselines.

Linear models use scikit-learn; neural baselines use Equinox modules split into a
trainable-array pytree and a static part so that they share :func:`birn.training.fit`
with the reactor models. Every neural baseline also exposes ``features`` (its last hidden
representation, before the linear readout) for variable-projection training with a
closed-form readout (D-0029, D-0030). The ``__call__`` methods are unchanged since Phase 3,
so earlier results remain bit-for-bit reproducible.
"""

from __future__ import annotations

from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from birn.network import TRAINING_SOLVER
from birn.solvers import SolverConfig, solve

__all__ = [
    "GRUForecaster",
    "GRURegressor",
    "MLPFeatures",
    "NeuralODESequence",
    "NeuralODEStatic",
    "esn_features",
    "lag_product_features",
    "lagged_inputs",
    "make_gru",
    "make_gru_forecaster",
    "make_linear_ssm",
    "make_mlp",
    "make_mlp_features",
    "make_neural_ode_sequence",
    "make_neural_ode_static",
    "split_module",
]


def split_module(module: eqx.Module, method: str = "__call__") -> tuple[object, Callable]:
    """Return ``(params, apply)`` with ``apply(params, *args) == module.<method>(*args)``."""
    params, static = eqx.partition(module, eqx.is_inexact_array)

    def apply(params, *args):
        return getattr(eqx.combine(params, static), method)(*args)

    return params, apply


def make_mlp(key: jax.Array, n_inputs: int, n_outputs: int, width: int = 16, depth: int = 1):
    """Tanh MLP; ``apply(params, x)`` maps one sample ``(n_inputs,) -> (n_outputs,)``."""
    module = eqx.nn.MLP(n_inputs, n_outputs, width, depth, activation=jnp.tanh, key=key)
    return split_module(module)


class MLPFeatures(eqx.Module):
    """One tanh hidden layer; ``features(x)`` is the hidden activation (no readout)."""

    hidden: eqx.nn.Linear

    def __init__(self, n_inputs: int, width: int, *, key: jax.Array):
        self.hidden = eqx.nn.Linear(n_inputs, width, key=key)

    def features(self, x: jax.Array) -> jax.Array:
        return jnp.tanh(self.hidden(x))


def make_mlp_features(key: jax.Array, n_inputs: int, width: int = 16):
    """``apply(params, x)`` maps one sample to its hidden layer ``(width,)``."""
    return split_module(MLPFeatures(n_inputs, width, key=key), method="features")


class GRURegressor(eqx.Module):
    """GRU cell scanned over a sequence with a linear readout of the hidden state."""

    cell: eqx.nn.GRUCell
    readout: eqx.nn.Linear

    def __init__(self, n_inputs: int, n_outputs: int, hidden: int, *, key: jax.Array):
        k_cell, k_out = jax.random.split(key)
        self.cell = eqx.nn.GRUCell(n_inputs, hidden, key=k_cell)
        self.readout = eqx.nn.Linear(hidden, n_outputs, key=k_out)

    def __call__(self, inputs: jax.Array) -> jax.Array:
        def body(h, u):
            h = self.cell(u, h)
            return h, self.readout(h)

        h0 = jnp.zeros(self.cell.hidden_size, dtype=inputs.dtype)
        _, outputs = jax.lax.scan(body, h0, inputs)
        return outputs

    def features(self, inputs: jax.Array) -> jax.Array:
        """Hidden states ``(T, hidden)``."""

        def body(h, u):
            h = self.cell(u, h)
            return h, h

        h0 = jnp.zeros(self.cell.hidden_size, dtype=inputs.dtype)
        _, states = jax.lax.scan(body, h0, inputs)
        return states


def make_gru(key: jax.Array, n_inputs: int, n_outputs: int, hidden: int, method: str = "__call__"):
    """``apply(params, inputs)`` maps ``(T, n_inputs) -> (T, n_outputs)``, or to the hidden
    states ``(T, hidden)`` with ``method="features"``."""
    return split_module(GRURegressor(n_inputs, n_outputs, hidden, key=key), method=method)


def lagged_inputs(u: np.ndarray, lags: int) -> np.ndarray:
    """Features ``[u[n], u[n-1], ..., u[n-lags+1]]`` (zeros before the sequence start)."""
    u = np.asarray(u, dtype=float)
    length, width = u.shape
    out = np.zeros((length, width * lags))
    for k in range(lags):
        out[k:, k * width : (k + 1) * width] = u[: length - k]
    return out


def lag_product_features(u: np.ndarray, lags: int) -> np.ndarray:
    """Second-order Volterra features: the ``lags`` most recent inputs and all their pairwise
    products (``lags + lags (lags + 1) / 2`` columns). Scalar input sequence of shape ``(T, 1)``.
    """
    linear = lagged_inputs(u, lags)
    if linear.shape[1] != lags:
        raise ValueError("lag_product_features expects a scalar input sequence of shape (T, 1)")
    rows, cols = np.triu_indices(lags)
    return np.concatenate([linear, linear[:, rows] * linear[:, cols]], axis=1)


def esn_features(seed: int, inputs: np.ndarray, n_units: int = 32, radius: float = 0.9):
    """Fixed random tanh echo state network (same construction as ``explore-reactor-zoo-v1``).

    Recurrent weights are standard normal rescaled to spectral radius ``radius``; input
    weights ``U[-1, 1]``, biases ``U[-0.5, 0.5]``. Returns states of shape ``(T, n_units)``.
    """
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((n_units, n_units))
    w *= radius / np.max(np.abs(np.linalg.eigvals(w)))
    w_in, bias = rng.uniform(-1, 1, n_units), rng.uniform(-0.5, 0.5, n_units)
    h = np.zeros(n_units)
    out = np.zeros((inputs.shape[0], n_units))
    for i, u in enumerate(np.asarray(inputs)[:, 0]):
        h = np.tanh(w @ h + w_in * u + bias)
        out[i] = h
    return out


def make_linear_ssm(key: jax.Array, n_states: int, kind: str = "diagonal"):
    """Trainable linear state-space model ``x[j] = A x[j-1] + b u[j]`` read out linearly.

    ``kind="diagonal"``: ``A = diag(sigmoid(raw_pole))`` with poles initialised at
    ``exp(-1 / tau)``, ``tau`` log-uniform in ``[0.5, 60]`` (the unconstrained-gain twin of a
    tank bank). ``kind="dense"``: full ``A`` initialised standard normal and rescaled to
    spectral radius 0.9, without any stability constraint during training.
    Returns ``(params, features)`` with ``features(params, inputs) -> (T, n_states)`` for
    inputs of shape ``(T, 1)``.
    """
    k_a, k_b = jax.random.split(key)
    gain = jax.random.normal(k_b, (n_states,))
    if kind == "diagonal":
        tau = jnp.exp(jax.random.uniform(k_a, (n_states,)) * np.log(60.0 / 0.5)) * 0.5
        pole = jnp.exp(-1.0 / tau)
        params = {"raw_pole": jnp.log(pole) - jnp.log1p(-pole), "gain": gain}

        def transition(params):
            return jnp.diag(jax.nn.sigmoid(params["raw_pole"]))

    elif kind == "dense":
        a = np.array(jax.random.normal(k_a, (n_states, n_states)))
        a *= 0.9 / np.max(np.abs(np.linalg.eigvals(a)))
        params = {"matrix": jnp.asarray(a), "gain": gain}

        def transition(params):
            return params["matrix"]

    else:
        raise ValueError(f"unknown kind {kind!r}")

    def features(params, inputs):
        a = transition(params)

        def body(x, u):
            x = a @ x + params["gain"] * u
            return x, x

        _, states = jax.lax.scan(body, jnp.zeros(n_states, dtype=inputs.dtype), inputs[:, 0])
        return states

    return params, features


# ---------------------------------------------------------------------------- Neural ODEs
def _autonomous_field(t, z, field):
    del t
    return field(z)


def _driven_field(t, z, args):
    del t
    field, u = args
    return field(jnp.concatenate([z, u]))


class NeuralODEStatic(eqx.Module):
    """Generic continuous-time baseline: ``z(0) = E x + b``, ``dz/dt = MLP(z)``, ``y = W z(T)``.

    Uses the same adaptive solver policy as the reactor models (failed solve -> NaN).
    """

    encoder: eqx.nn.Linear
    field: eqx.nn.MLP
    readout: eqx.nn.Linear
    horizon: float = eqx.field(static=True)
    solver: SolverConfig = eqx.field(static=True)

    def __init__(self, n_inputs, n_outputs, state, width, horizon, solver, *, key):
        k_enc, k_field, k_out = jax.random.split(key, 3)
        self.encoder = eqx.nn.Linear(n_inputs, state, key=k_enc)
        self.field = eqx.nn.MLP(state, state, width, 1, activation=jnp.tanh, key=k_field)
        self.readout = eqx.nn.Linear(state, n_outputs, key=k_out)
        self.horizon = float(horizon)
        self.solver = solver

    def __call__(self, x: jax.Array) -> jax.Array:
        z0 = self.encoder(x)
        result = solve(
            _autonomous_field, z0, jnp.array([0.0, self.horizon]), self.field, self.solver
        )
        return self.readout(jnp.where(result.success, result.ys[-1], jnp.nan))

    def features(self, x: jax.Array) -> jax.Array:
        """Final state ``z(T)`` (NaN if the solve failed)."""
        z0 = self.encoder(x)
        result = solve(
            _autonomous_field, z0, jnp.array([0.0, self.horizon]), self.field, self.solver
        )
        return jnp.where(result.success, result.ys[-1], jnp.nan)


class NeuralODESequence(eqx.Module):
    """``dz/dt = MLP([z, u_n])`` over each input interval, ``z(0) = 0``, ``y_n = W z_n``."""

    field: eqx.nn.MLP
    readout: eqx.nn.Linear
    state: int = eqx.field(static=True)
    interval: float = eqx.field(static=True)
    solver: SolverConfig = eqx.field(static=True)

    def __init__(self, n_inputs, n_outputs, state, width, interval, solver, *, key):
        k_field, k_out = jax.random.split(key)
        self.field = eqx.nn.MLP(state + n_inputs, state, width, 1, activation=jnp.tanh, key=k_field)
        self.readout = eqx.nn.Linear(state, n_outputs, key=k_out)
        self.state = int(state)
        self.interval = float(interval)
        self.solver = solver

    def __call__(self, inputs: jax.Array) -> jax.Array:
        ts = jnp.array([0.0, self.interval])

        def body(z, u):
            result = solve(_driven_field, z, ts, (self.field, u), self.solver)
            z = jnp.where(result.success, result.ys[-1], jnp.nan)
            return z, self.readout(z)

        _, outputs = jax.lax.scan(body, jnp.zeros(self.state, dtype=inputs.dtype), inputs)
        return outputs

    def features(self, inputs: jax.Array) -> jax.Array:
        """States ``z_n`` at the end of every interval, ``(T, state)``."""
        ts = jnp.array([0.0, self.interval])

        def body(z, u):
            result = solve(_driven_field, z, ts, (self.field, u), self.solver)
            z = jnp.where(result.success, result.ys[-1], jnp.nan)
            return z, z

        _, states = jax.lax.scan(body, jnp.zeros(self.state, dtype=inputs.dtype), inputs)
        return states


def make_neural_ode_static(
    key, n_inputs, n_outputs, state=16, width=16, horizon=5.0, solver=None, method="__call__"
):
    """``apply(params, x)`` maps one sample ``(n_inputs,) -> (n_outputs,)``, or to ``z(T)``
    with ``method="features"``."""
    solver = TRAINING_SOLVER if solver is None else solver
    module = NeuralODEStatic(n_inputs, n_outputs, state, width, horizon, solver, key=key)
    return split_module(module, method=method)


def make_neural_ode_sequence(
    key, n_inputs, n_outputs, state=16, width=16, interval=1.0, solver=None, method="__call__"
):
    """``apply(params, inputs)`` maps ``(T, n_inputs) -> (T, n_outputs)``, or to the states
    ``(T, state)`` with ``method="features"``."""
    solver = TRAINING_SOLVER if solver is None else solver
    module = NeuralODESequence(n_inputs, n_outputs, state, width, interval, solver, key=key)
    return split_module(module, method=method)


# ---------------------------------------------------------------------------- forecasting GRU
class GRUForecaster(eqx.Module):
    """Autoregressive GRU for forecasting a scalar series from its first ``K`` values.

    At step ``n`` the cell receives ``[previous value, observed flag, controls]`` where the
    previous value is the observation for ``n <= K`` and the model's own prediction
    afterwards (free rollout); the output is the prediction for step ``n``. The first
    "previous value" is zero with flag 0.
    """

    cell: eqx.nn.GRUCell
    readout: eqx.nn.Linear

    def __init__(self, n_controls: int, hidden: int, *, key: jax.Array):
        k_cell, k_out = jax.random.split(key)
        self.cell = eqx.nn.GRUCell(2 + n_controls, hidden, key=k_cell)
        self.readout = eqx.nn.Linear(hidden, 1, key=k_out)

    def __call__(self, observed: jax.Array, controls: jax.Array, n_steps: int) -> jax.Array:
        """``observed``: ``(K,)`` values; ``controls``: ``(n_controls,)`` held constant.
        Returns predictions for steps ``1..n_steps`` (``(n_steps,)``)."""
        n_observed = observed.shape[0]
        padded = jnp.concatenate([observed, jnp.zeros(n_steps - n_observed, observed.dtype)])
        zero = jnp.zeros((), observed.dtype)

        def body(carry, inputs):
            h, previous_prediction = carry
            index, previous_observation = inputs
            use_observation = (index >= 1) & (index <= n_observed)
            previous = jnp.where(use_observation, previous_observation, previous_prediction)
            flag = jnp.where(use_observation, 1.0, 0.0)
            previous = jnp.where(index == 0, zero, previous)
            h = self.cell(jnp.concatenate([jnp.stack([previous, flag]), controls]), h)
            prediction = self.readout(h)[0]
            return (h, prediction), prediction

        shifted = jnp.concatenate([jnp.zeros(1, observed.dtype), padded[:-1]])
        h0 = jnp.zeros(self.cell.hidden_size, dtype=observed.dtype)
        _, predictions = jax.lax.scan(body, (h0, zero), (jnp.arange(n_steps), shifted))
        return predictions


def make_gru_forecaster(key: jax.Array, n_controls: int, hidden: int):
    """``apply(params, observed, controls, n_steps) -> (n_steps,)``."""
    return split_module(GRUForecaster(n_controls, hidden, key=key))
