"""BIRN-Plant differentiability: autodiff vs analytic derivatives and central differences."""

import jax
import jax.numpy as jnp
import numpy as np

from birn.plant import (
    bounded_time_constant,
    cascade_rollout,
    cascade_transition,
    cstr_bank,
    cstr_step,
    delay_line,
    mix_signals,
    second_order_batch,
    tanks_in_series_rates,
)
from birn.readout import ridge_fit, ridge_predict
from tolerances import FD_STEP, GRADIENT_ATOL, GRADIENT_RTOL

RNG = np.random.default_rng(11)
INPUTS = jnp.asarray(RNG.uniform(0.0, 1.0, 40))
TARGETS = jnp.asarray(RNG.uniform(0.0, 1.0, (40, 1)))


def central_difference(fn, x, step=FD_STEP):
    x = np.asarray(x, dtype=float)
    grad = np.zeros_like(x)
    for index in np.ndindex(x.shape):
        up, down = x.copy(), x.copy()
        up[index] += step
        down[index] -= step
        grad[index] = (float(fn(jnp.asarray(up))) - float(fn(jnp.asarray(down)))) / (2 * step)
    return grad


def assert_gradient(fn, x):
    auto = np.asarray(jax.grad(fn)(jnp.asarray(x, dtype=float)))
    assert np.all(np.isfinite(auto))
    np.testing.assert_allclose(
        auto, central_difference(fn, x), rtol=GRADIENT_RTOL, atol=GRADIENT_ATOL
    )
    return auto


def test_cstr_step_gradient_wrt_time_constant_is_analytic():
    m, u, dt, tau = 0.3, 1.7, 0.8, 2.5
    auto = jax.grad(lambda t: cstr_step(m, u, dt, 1.0 / t))(tau)
    analytic = (m - u) * np.exp(-dt / tau) * dt / tau**2
    np.testing.assert_allclose(auto, analytic, rtol=GRADIENT_RTOL, atol=GRADIENT_ATOL)
    # The closed-valve limit has a finite derivative with respect to the rate.
    np.testing.assert_allclose(
        jax.grad(lambda a: cstr_step(m, u, dt, a))(0.0), (u - m) * dt, rtol=1e-12
    )


def test_cstr_bank_gradient_through_bounded_time_constants():
    def loss(raw):
        rates = 1.0 / bounded_time_constant(raw, 0.2, 30.0)
        return jnp.mean((cstr_bank(INPUTS, rates).sum(axis=1) - TARGETS[:, 0]) ** 2)

    assert_gradient(loss, np.array([-2.0, -0.5, 0.3, 1.5]))


def test_cascade_gradient_wrt_total_residence_time():
    def loss(total_time):
        states = cascade_rollout(INPUTS, tanks_in_series_rates(8, total_time))
        return jnp.mean((states[:, -1] - TARGETS[:, 0]) ** 2)

    assert_gradient(loss, 3.3)


def test_cascade_gradient_wrt_heterogeneous_rates():
    def loss(rates):
        return jnp.sum(cascade_rollout(INPUTS, rates, dt=0.6)[-1] ** 2)

    assert_gradient(loss, np.array([0.8, 2.5, 0.3, 1.2, 4.0]))


def test_matrix_exponential_transition_gradient():
    def scalar(rates):
        a_d, b_d = cascade_transition(rates, 0.9)
        return jnp.sum(jnp.sin(a_d)) + jnp.sum(b_d**2)

    assert_gradient(scalar, np.array([0.5, 1.5, 3.0]))


def test_delay_gradient_inside_an_interpolation_interval():
    """Away from knots the tap is linear in tau: d z[j] / d tau = u[j-d-1] - u[j-d]."""

    def loss(delays):
        taps, _ = delay_line(INPUTS, delays, max_delay=8)
        return jnp.sum(taps[10:] * TARGETS[10:])

    auto = assert_gradient(loss, np.array([0.4, 2.7, 6.5]))
    u, y = np.asarray(INPUTS), np.asarray(TARGETS)[:, 0]
    for k, d in enumerate((0, 2, 6)):
        j = np.arange(10, 40)
        np.testing.assert_allclose(auto[k], np.sum((u[j - d - 1] - u[j - d]) * y[j]), rtol=1e-10)


def test_delay_gradient_at_a_knot_is_the_right_derivative():
    def loss(delay):
        taps, _ = delay_line(INPUTS, jnp.reshape(delay, (1,)), max_delay=8)
        return jnp.sum(taps[10:, 0] * TARGETS[10:, 0])

    auto = float(jax.grad(loss)(3.0))
    right = (float(loss(jnp.asarray(3.0 + FD_STEP))) - float(loss(jnp.asarray(3.0)))) / FD_STEP
    left = (float(loss(jnp.asarray(3.0))) - float(loss(jnp.asarray(3.0 - FD_STEP)))) / FD_STEP
    np.testing.assert_allclose(auto, right, rtol=GRADIENT_RTOL, atol=GRADIENT_ATOL)
    assert abs(left - right) > 1e-3  # the derivative jumps at integer delays


def test_second_order_batch_gradients_are_analytic():
    x, kappa = 1.3, 0.7
    np.testing.assert_allclose(
        jax.grad(second_order_batch, argnums=1)(x, kappa),
        -(x**2) / (1 + kappa * x) ** 2,
        rtol=GRADIENT_RTOL,
        atol=GRADIENT_ATOL,
    )
    np.testing.assert_allclose(
        jax.grad(second_order_batch, argnums=0)(x, kappa),
        1.0 / (1 + kappa * x) ** 2,
        rtol=GRADIENT_RTOL,
        atol=GRADIENT_ATOL,
    )


def test_mix_signals_gradient_wrt_logits():
    signals = jnp.asarray(RNG.normal(size=(4, 6)))
    assert_gradient(lambda logits: jnp.sum(mix_signals(logits, signals) ** 2), RNG.normal(size=4))


def test_variable_projection_gradient_through_the_ridge_solve():
    """Reduced objective: closed-form ridge readout on plant features, gradient in tau only."""

    def reduced_loss(params):
        bank = cstr_bank(INPUTS, 1.0 / bounded_time_constant(params[:3], 0.2, 30.0))
        line = cascade_rollout(INPUTS, tanks_in_series_rates(4, 1.0 + jnp.exp(params[3])))
        features = jnp.concatenate([bank, line], axis=1)[5:]
        fit = ridge_fit(features, TARGETS[5:], alpha=1e-3)
        return jnp.mean((ridge_predict(fit, features) - TARGETS[5:]) ** 2)

    assert_gradient(reduced_loss, np.array([-1.0, 0.2, 1.4, 0.5]))
    jitted = jax.jit(jax.grad(reduced_loss))(jnp.array([-1.0, 0.2, 1.4, 0.5]))
    assert np.all(np.isfinite(jitted))
