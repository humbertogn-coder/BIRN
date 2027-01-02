"""Closed-form chemical kinetics used as activations and interaction layers.

All maps are exact solutions of mass-action rate equations at a fixed dimensionless time
(``k t`` absorbed into the rate parameters). Inputs to the *chemical* maps are
concentrations ``c >= 0``; signed pre-activations are handled by the extensions in
:func:`signed`. Known mathematical equivalences are stated explicitly and tested in
``tests/test_hybrid.py``; they are not claimed as properties specific to chemistry.

Single-species maps (concentration ``c`` -> amount after time ``t``), with the equivalent
known function:

* ``first_order``: A -> P, ``c e^{-k}``. A linear map: no nonlinearity at all.
* ``second_order``: 2A -> P, ``c / (1 + alpha c)``. Same family as Michaelis-Menten; its odd
  extension is a trainable softsign.
* ``general_order``: n A -> P, ``c (1 + (n-1) alpha c^{n-1})^{-1/(n-1)}``. n = 2 is softsign,
  n = 3 is the inverse square root unit (ISRU), n -> 1 is linear.
* ``inhibition``: substrate-inhibition (Haldane) rate ``c / (1 + a c + b c^2)``, a rational
  function of degree (1, 2).
* ``autocatalytic``: A + B -> 2B with fuel ``a``, B from seed ``c``:
  ``c (a + c) / (c + a e^{-(a + c) tau})`` (logistic growth in time).
* ``competitive``: A -> P1 (k1) competing with 2A -> P2 (k2):
  ``P1 = ln(1 + u g c) / u`` with ``u = k2/k1``, ``g = 1 - e^{-k1 t}`` (symmetric logarithm).

Two-species maps (pairs of concentrations ``a, b``):

* ``bimolecular``: A + B <=> P with forward/reverse constants (``kf t``, ``kr t``); exact
  Riccati solution. Limits: ``kf -> 0`` gives ``kf a b`` (product); ``t -> inf`` with
  ``kr -> 0`` gives ``min(a, b)``.
* ``equilibrium``: A + B <=> P at equilibrium (``K = kf/kr``): smaller root of the mass
  balance, a smooth minimum.
* ``catalytic``: A + E -> P + E (E unchanged): ``a (1 - e^{-k e})``, a multiplicative gate.
* ``competitive_binding``: Michaelis-Menten rate of A with competing substrate B,
  ``(a/Ka) / (1 + a/Ka + b/Kb)``: divisive normalization.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

TINY = 1e-12


# Each single-species map is written c * h(c); h is the "ratio" form used by the odd
# extension x * h(|x|), whose derivative at x = 0 is h(0) (sign(x) * f(|x|) would give 0
# under automatic differentiation).
def first_order_ratio(c, k):
    return jnp.exp(-k) * jnp.ones_like(c)


def second_order_ratio(c, alpha):
    return 1.0 / (1.0 + alpha * c)


def general_order_ratio(c, alpha, n):
    """``n > 1``; ``c^{n-1}`` uses ``max(c, TINY)``."""
    p = n - 1.0
    cp = jnp.maximum(c, TINY) ** p
    return (1.0 + p * alpha * cp) ** (-1.0 / p)


def inhibition_ratio(c, a, b):
    return 1.0 / (1.0 + a * c + b * c * c)


def autocatalytic_ratio(c, a, tau):
    return (a + c) / (c + a * jnp.exp(-(a + c) * tau))


def competitive_ratio(c, u, g):
    z = u * g * c
    small = z < 1e-8
    zz = jnp.where(small, 1.0, z)
    return g * jnp.where(small, 1.0 - 0.5 * z, jnp.log1p(zz) / zz)


RATIOS = {
    "first_order": first_order_ratio,
    "second_order": second_order_ratio,
    "general_order": general_order_ratio,
    "inhibition": inhibition_ratio,
    "autocatalytic": autocatalytic_ratio,
    "competitive": competitive_ratio,
}


def first_order(c, k):
    return c * first_order_ratio(c, k)


def second_order(c, alpha):
    return c * second_order_ratio(c, alpha)


def general_order(c, alpha, n):
    return c * general_order_ratio(c, alpha, n)


def inhibition(c, a, b):
    return c * inhibition_ratio(c, a, b)


def autocatalytic(c, a, tau):
    """B(tau) for A + B -> 2B with A(0) = a, B(0) = c (rate constant absorbed in tau)."""
    return c * autocatalytic_ratio(c, a, tau)


def competitive(c, u, g):
    """First-order product when 2A -> P2 competes; ``u = k2/k1 > 0``, ``0 < g < 1``."""
    return c * competitive_ratio(c, u, g)


def _phi(delta):
    """(1 - e^{-delta}) / delta, stable at delta -> 0."""
    small = delta < 1e-6
    d = jnp.where(small, 1.0, delta)
    return jnp.where(small, 1.0 - 0.5 * delta, -jnp.expm1(-d) / d)


def bimolecular(a, b, kf, kr):
    """Product of A + B <=> P after unit time from (a, b, 0); kf, kr > 0.

    x' = kf (a - x)(b - x) - kr x. With roots x1 <= x2 of the right-hand side,
    x(t) = x1 x2 phi / (1 + x1 phi), phi = kf t (1 - e^{-delta})/delta, delta = kf t (x2-x1).
    """
    s = kf * (a + b) + kr
    disc = (kf * (a - b)) ** 2 + 2.0 * kf * kr * (a + b) + kr * kr
    root = jnp.sqrt(disc)
    x1 = 2.0 * kf * a * b / (s + root)
    x2 = (s + root) / (2.0 * kf)
    phi = kf * _phi(root)  # delta = kf (x2 - x1) = root, t = 1
    return x1 * x2 * phi / (1.0 + x1 * phi)


def equilibrium(a, b, K):
    """Equilibrium product of A + B <=> P, K (a - x)(b - x) = x: smaller root."""
    s = a + b + 1.0 / K
    return 2.0 * a * b / (s + jnp.sqrt(jnp.maximum(s * s - 4.0 * a * b, 0.0) + TINY))


def catalytic(a, e, k):
    return a * (-jnp.expm1(-k * e))


def competitive_binding(a, b, ka, kb):
    return (a / ka) / (1.0 + a / ka + b / kb)


def signed(name: str, x, *params, mode: str = "odd", params_neg=None):
    """Apply the single-species map ``name`` to signed pre-activations.

    * ``odd``: ``x h(|x|)`` = ``sign(x) f(|x|)`` (odd symmetric, no information loss);
    * ``softplus``: ``f(softplus(x))`` (inputs mapped to concentrations; output >= 0);
    * ``split``: two species ``relu(x)`` and ``relu(-x)`` with separate parameters
      (``params_neg``): ``f(relu(x)) - f(relu(-x))``; its derivative at exactly 0 is 0
      (relu convention), elsewhere it is the odd extension with side-specific parameters.
    """
    ratio = RATIOS[name]
    if mode == "odd":
        return x * ratio(jnp.abs(x), *params)
    if mode == "softplus":
        c = jax.nn.softplus(x)
        return c * ratio(c, *params)
    if mode == "split":
        cp, cn = jax.nn.relu(x), jax.nn.relu(-x)
        return cp * ratio(cp, *params) - cn * ratio(cn, *params_neg)
    raise ValueError(mode)
