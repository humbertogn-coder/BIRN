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
    "lagged_inputs",
    "make_gru",
    "make_gru_forecaster",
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
