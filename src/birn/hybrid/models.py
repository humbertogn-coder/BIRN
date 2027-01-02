"""BIRN-Hybrid models and controls (pure JAX, functional).

Every model maps ``x (n, d) -> y (n,)``. Three architecture families:

* ``mlp``:  Dense(W) -> act -> Dense(W) -> act -> Dense(1). ``act`` is a conventional,
  trainable or chemical activation (variant A).
* ``int``:  Dense(W) -> GELU -> Dense(W) -> interaction block -> Dense(1) (variant B). The
  block maps pre-activations ``h`` to concentrations ``c = softplus(h)`` and returns
  ``[c, P]`` where ``P`` has one feature per sparse pair ``(i, i+1 mod W)``. Each pair reacts
  in its own compartment (species are copied, not shared), so every pair has a closed form.
* ``res``:  Dense(W) -> GELU -> h + lambda * Dense(inner(Dense(h))) -> Dense(1) (variant C);
  ``lambda`` is a trainable scalar initialised at 0.
* ``mult``: Dense(W) -> GELU -> (U h + b) * (V h + c) -> Dense(1) (multiplicative/bilinear
  Hadamard control).

Positive parameters use ``softplus(raw) + 1e-4``. Parameter counts include every
activation, reaction, mixture and residual parameter.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from birn.hybrid import kinetics as K

POS_FLOOR = 1e-4
_SP_INV_1 = float(np.log(np.expm1(1.0)))  # softplus^{-1}(1)
PADE_INIT = (0.1145, 0.5892, 0.5421, 0.1327, 0.2074, 0.2071)  # fit to leaky ReLU on [-3, 3]
POLY_INIT = (0.145, 0.5, 0.174, 0.0)  # cubic fit to GELU on [-3, 3]
N_MIN, N_MAX = 1.1, 4.0
CHEM_MIX_KINDS = ("second_order", "inhibition", "autocatalytic", "competitive")
CONV_MIX_KINDS = ("tanh", "gelu", "silu", "softplus")


def pos(raw):
    return jax.nn.softplus(raw) + POS_FLOOR


def sp_inv(v):
    return float(np.log(np.expm1(v - POS_FLOOR)))


def dense_init(key, n_in, n_out):
    return {"w": jax.random.normal(key, (n_in, n_out)) / np.sqrt(n_in), "b": jnp.zeros(n_out)}


def dense(p, x):
    return x @ p["w"] + p["b"]


# --------------------------------------------------------------------------- activations
FIXED_ACTS = {
    "relu": jax.nn.relu,
    "tanh": jnp.tanh,
    "gelu": jax.nn.gelu,
    "silu": jax.nn.silu,
    "softplus": jax.nn.softplus,
    "softsign": lambda x: x / (1.0 + jnp.abs(x)),
}


def act_init(kind: str, width: int) -> dict:
    full = lambda v: jnp.full(width, v)  # noqa: E731
    if kind in FIXED_ACTS:
        return {}
    if kind == "rational":
        return {"pade": jnp.asarray(PADE_INIT)}
    if kind == "poly":
        return {"poly": jnp.asarray(POLY_INIT)}
    if kind == "chem_first":
        return {"k": full(sp_inv(0.5))}
    if kind in ("chem2", "chem2_softplus"):
        return {"alpha": full(sp_inv(1.0))}
    if kind == "chem2_split":
        return {"alpha_p": full(sp_inv(1.0)), "alpha_n": full(sp_inv(1.0))}
    if kind == "chem_order":
        n0 = (2.0 - N_MIN) / (N_MAX - N_MIN)
        return {"alpha": full(sp_inv(1.0)), "n": full(float(np.log(n0 / (1 - n0))))}
    if kind == "chem_inhib":
        return {"a": full(sp_inv(1.0)), "b": full(sp_inv(0.1))}
    if kind == "chem_auto":
        return {"a": full(sp_inv(1.0)), "tau": full(sp_inv(0.5))}
    if kind == "chem_comp":
        return {"u": full(sp_inv(1.0)), "g": full(0.0)}
    if kind == "chem_mix":
        return {
            "logits": jnp.zeros((width, len(CHEM_MIX_KINDS))),
            **{f"s_{k}": v for k, v in act_init("chem2", width).items()},
            **{f"i_{k}": v for k, v in act_init("chem_inhib", width).items()},
            **{f"a_{k}": v for k, v in act_init("chem_auto", width).items()},
            **{f"c_{k}": v for k, v in act_init("chem_comp", width).items()},
        }
    if kind == "mix_conv":
        return {"logits": jnp.zeros((width, len(CONV_MIX_KINDS)))}
    raise ValueError(kind)


def _chem_components(p, x, prefix=""):
    g = lambda k: p[prefix + k]  # noqa: E731
    return {
        "second_order": K.signed("second_order", x, pos(g("alpha"))),
        "inhibition": K.signed("inhibition", x, pos(g("a")), pos(g("b"))),
        "autocatalytic": K.signed("autocatalytic", x, pos(g("a")), pos(g("tau"))),
        "competitive": K.signed("competitive", x, pos(g("u")), jax.nn.sigmoid(g("g"))),
    }


def act_apply(kind: str, p: dict, x):
    if kind in FIXED_ACTS:
        return FIXED_ACTS[kind](x)
    if kind == "rational":
        a0, a1, a2, a3, b1, b2 = p["pade"]
        num = a0 + x * (a1 + x * (a2 + x * a3))
        return num / (1.0 + jnp.abs(b1 * x) + jnp.abs(b2 * x * x))
    if kind == "poly":
        a0, a1, a2, a3 = p["poly"]
        return a0 + x * (a1 + x * (a2 + x * a3))
    if kind == "chem_first":
        return K.signed("first_order", x, pos(p["k"]))
    if kind == "chem2":
        return K.signed("second_order", x, pos(p["alpha"]))
    if kind == "chem2_softplus":
        return K.signed("second_order", x, pos(p["alpha"]), mode="softplus")
    if kind == "chem2_split":
        return K.signed(
            "second_order", x, pos(p["alpha_p"]), mode="split", params_neg=(pos(p["alpha_n"]),)
        )
    if kind == "chem_order":
        n = N_MIN + (N_MAX - N_MIN) * jax.nn.sigmoid(p["n"])
        return K.signed("general_order", x, pos(p["alpha"]), n)
    if kind == "chem_inhib":
        return K.signed("inhibition", x, pos(p["a"]), pos(p["b"]))
    if kind == "chem_auto":
        return K.signed("autocatalytic", x, pos(p["a"]), pos(p["tau"]))
    if kind == "chem_comp":
        return K.signed("competitive", x, pos(p["u"]), jax.nn.sigmoid(p["g"]))
    if kind == "chem_mix":
        w = jax.nn.softmax(p["logits"], axis=-1)
        comps = {
            "second_order": K.signed("second_order", x, pos(p["s_alpha"])),
            "inhibition": K.signed("inhibition", x, pos(p["i_a"]), pos(p["i_b"])),
            "autocatalytic": K.signed("autocatalytic", x, pos(p["a_a"]), pos(p["a_tau"])),
            "competitive": K.signed("competitive", x, pos(p["c_u"]), jax.nn.sigmoid(p["c_g"])),
        }
        return sum(w[:, i] * comps[k] for i, k in enumerate(CHEM_MIX_KINDS))
    if kind == "mix_conv":
        w = jax.nn.softmax(p["logits"], axis=-1)
        return sum(w[:, i] * FIXED_ACTS[k](x) for i, k in enumerate(CONV_MIX_KINDS))
    raise ValueError(kind)


# ------------------------------------------------------------------------- interactions
INTERACTIONS = (
    "kinetic",
    "equilibrium",
    "catalytic",
    "competitive",
    "product",
    "softmin",
    "both",
    "poly",
)
CHEM_INTERACTIONS = ("kinetic", "equilibrium", "catalytic", "competitive")


def pairs(width: int):
    i = np.arange(width)
    return i, (i + 1) % width


def int_out_factor(kind: str) -> int:
    return 3 if kind == "both" else 2


def int_init(kind: str, width: int) -> dict:
    full = lambda v: jnp.full(width, v)  # noqa: E731
    return {
        "kinetic": lambda: {"kf": full(sp_inv(1.0)), "kr": full(sp_inv(0.1))},
        "equilibrium": lambda: {"K": full(sp_inv(1.0))},
        "catalytic": lambda: {"k": full(sp_inv(1.0))},
        "competitive": lambda: {"ka": full(sp_inv(1.0)), "kb": full(sp_inv(1.0))},
        "product": lambda: {"w": full(1.0)},
        "softmin": lambda: {"tau": full(sp_inv(0.5))},
        "both": lambda: {"w": full(1.0), "tau": full(sp_inv(0.5))},
        "poly": lambda: {"w": full(1.0)},
    }[kind]()


def softmin(a, b, tau):
    return -tau * jnp.logaddexp(-a / tau, -b / tau)


def int_apply(kind: str, p: dict, h):
    c = jax.nn.softplus(h)
    i, j = pairs(h.shape[-1])
    a, b = c[..., i], c[..., j]
    if kind == "kinetic":
        out = K.bimolecular(a, b, pos(p["kf"]), pos(p["kr"]))
    elif kind == "equilibrium":
        out = K.equilibrium(a, b, pos(p["K"]))
    elif kind == "catalytic":
        out = K.catalytic(a, b, pos(p["k"]))
    elif kind == "competitive":
        out = K.competitive_binding(a, b, pos(p["ka"]), pos(p["kb"]))
    elif kind == "product":
        out = p["w"] * a * b
    elif kind == "softmin":
        out = softmin(a, b, pos(p["tau"]))
    elif kind == "both":
        return jnp.concatenate([c, p["w"] * a * b, softmin(a, b, pos(p["tau"]))], axis=-1)
    elif kind == "poly":
        out = p["w"] * h[..., i] * h[..., j]
    else:
        raise ValueError(kind)
    return jnp.concatenate([c, out], axis=-1)


# ------------------------------------------------------------------------------ models
BASELINES_A = (
    "relu",
    "tanh",
    "gelu",
    "silu",
    "softplus",
    "softsign",
    "rational",
    "poly",
    "mix_conv",
)
CHEM_A = (
    "chem2",
    "chem2_softplus",
    "chem2_split",
    "chem_order",
    "chem_inhib",
    "chem_auto",
    "chem_comp",
    "chem_mix",
)
SANITY_A = ("chem_first",)
CHEM_B = tuple(f"int_{k}" for k in CHEM_INTERACTIONS)
BASELINES_B = ("int_product", "int_softmin", "int_both", "int_poly", "mult")
CHEM_C = ("res_chem", "res_int")
BASELINES_C = ("res_conv",)
ALL_MODELS = BASELINES_A + CHEM_A + SANITY_A + CHEM_B + BASELINES_B + CHEM_C + BASELINES_C
CHEMICAL = set(CHEM_A) | set(CHEM_B) | set(CHEM_C)


def build(name: str, d_in: int, width: int):
    """Return ``(init(key) -> params, apply(params, x) -> y, aux(params, x) -> dict)``."""
    if name.startswith("int_"):
        kind = name[4:]
        f = int_out_factor(kind)

        def init(key):
            k1, k2, k3 = jax.random.split(key, 3)
            return {
                "d1": dense_init(k1, d_in, width),
                "d2": dense_init(k2, width, width),
                "int": int_init(kind, width),
                "out": dense_init(k3, f * width, 1),
            }

        def apply(p, x):
            h = jax.nn.gelu(dense(p["d1"], x))
            z = int_apply(kind, p["int"], dense(p["d2"], h))
            return dense(p["out"], z)[..., 0]

        return init, apply, lambda p, x: {}

    if name == "mult":

        def init(key):
            k1, k2, k3, k4 = jax.random.split(key, 4)
            return {
                "d1": dense_init(k1, d_in, width),
                "u": dense_init(k2, width, width),
                "v": dense_init(k3, width, width),
                "out": dense_init(k4, width, 1),
            }

        def apply(p, x):
            h = jax.nn.gelu(dense(p["d1"], x))
            return dense(p["out"], dense(p["u"], h) * dense(p["v"], h))[..., 0]

        return init, apply, lambda p, x: {}

    if name.startswith("res_"):
        inner = name[4:]

        def init(key):
            k1, k2, k3, k4 = jax.random.split(key, 4)
            mid = 2 * width if inner == "int" else width
            p = {
                "d1": dense_init(k1, d_in, width),
                "ra": dense_init(k2, width, width),
                "rb": dense_init(k3, mid, width),
                "lam": jnp.zeros(()),
                "out": dense_init(k4, width, 1),
            }
            if inner == "chem":
                p["act"] = act_init("chem2", width)
            elif inner == "int":
                p["int"] = int_init("kinetic", width)
            return p

        def branch(p, h):
            z = dense(p["ra"], h)
            if inner == "chem":
                z = act_apply("chem2", p["act"], z)
            elif inner == "int":
                z = int_apply("kinetic", p["int"], z)
            else:
                z = jax.nn.gelu(z)
            return dense(p["rb"], z)

        def apply(p, x):
            h = jax.nn.gelu(dense(p["d1"], x))
            return dense(p["out"], h + p["lam"] * branch(p, h))[..., 0]

        def aux(p, x):
            h = jax.nn.gelu(dense(p["d1"], x))
            contrib = p["lam"] * branch(p, h)
            ratio = jnp.linalg.norm(contrib, axis=-1) / (jnp.linalg.norm(h, axis=-1) + 1e-12)
            return {"lam": p["lam"], "contribution_ratio": jnp.mean(ratio)}

        return init, apply, aux

    kind = name  # mlp family

    def init(key):
        k1, k2, k3 = jax.random.split(key, 3)
        return {
            "d1": dense_init(k1, d_in, width),
            "a1": act_init(kind, width),
            "d2": dense_init(k2, width, width),
            "a2": act_init(kind, width),
            "out": dense_init(k3, width, 1),
        }

    def apply(p, x):
        h = act_apply(kind, p["a1"], dense(p["d1"], x))
        h = act_apply(kind, p["a2"], dense(p["d2"], h))
        return dense(p["out"], h)[..., 0]

    def aux(p, x):
        out = {}
        if kind in ("chem_mix", "mix_conv"):
            out["mix_weights"] = jnp.stack(
                [jax.nn.softmax(p[a]["logits"], -1).mean(0) for a in ("a1", "a2")]
            )
        if kind == "chem_order":
            out["order"] = jnp.stack(
                [N_MIN + (N_MAX - N_MIN) * jax.nn.sigmoid(p[a]["n"]).mean() for a in ("a1", "a2")]
            )
        if kind in ("chem2", "chem2_softplus"):
            out["alpha"] = jnp.stack([jnp.median(pos(p[a]["alpha"])) for a in ("a1", "a2")])
        return out

    return init, apply, aux


def count_params(params) -> int:
    return int(sum(int(np.prod(np.shape(x))) for x in jax.tree_util.tree_leaves(params)))


def width_for_budget(name: str, d_in: int, target: int, max_width: int = 96) -> tuple[int, int]:
    """Width whose total parameter count is closest to ``target``."""
    best = None
    for w in range(2, max_width + 1):
        init, _, _ = build(name, d_in, w)
        n = count_params(jax.eval_shape(init, jax.random.PRNGKey(0)))
        if best is None or abs(n - target) < abs(best[1] - target):
            best = (w, n)
    return best
