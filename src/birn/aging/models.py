"""Models for the synthetic ageing study (`docs/AGING_PROTOCOL.md`).

All models predict, for one cell with conditions ``cond = (T [K], I_c, I_d)``, the discharge
capacity ``Q[n]`` and the coulombic inefficiency ``eps[n] = 1 - CE[n]`` for cycles
``n = 1..N``. Two kinds:

* ``latent`` models (mechanistic, BIRN-Physics, semi-empirical, PINN, Neural ODE) simulate
  a cell from its conditions and a per-cell latent vector ``z`` (3 entries). ``z`` is fitted
  jointly with the global parameters on training cells and, for a new cell, on its
  context cycles only (``birn.aging.fitting``);
* ``sequence`` models (GRU, LSTM) read the context observations as inputs.

Physical knowledge given to each model (the same or less than the mechanistic model):

=================  ===========================================================================
mechanistic        mechanisms, states, lithium conservation, Arrhenius, **rate-law forms**;
                   unknown: 3 prefactors, 3 activation energies, current order, electrolyte
                   yield (8 parameters)
pinn               the same equations as ``mechanistic``, imposed as a soft residual on a
                   neural representation of the states
birn_physics       mechanisms as a reaction network (species, stoichiometry, which phase of
                   the cycle each acts in), lithium conservation, Arrhenius; **rate laws
                   unknown**: generalized mass action with learned kinetic orders in
                   ``s, Q, E, I_c`` (19 parameters)
semi_empirical     common practice: power laws in time and in charge throughput, constant
                   parasitic charge per cycle (8 parameters); mis-specified on purpose
neural_ode         none (MLP vector field on a 4-dimensional latent state)
gru, lstm          none
=================  ===========================================================================

No model receives true parameter values. Initial values are generic and derived from the
training data only (``stats``), with the same rule for all physical models.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from birn.aging.generator import GAS_CONSTANT, REST_HOURS, S0, S_REF, T_REF

__all__ = [
    "EA_UNIT",
    "MODEL_NAMES",
    "REFERENCE_STATE",
    "BIRNPhysicsModel",
    "MechanisticModel",
    "NeuralODEModel",
    "PINNModel",
    "RecurrentModel",
    "SemiEmpiricalModel",
    "arrhenius",
    "make_model",
    "training_stats",
]

EA_SCALE = 1e3 / GAS_CONSTANT
EA_UNIT = 50.0  # kJ/mol; activation energies are stored as Ea / EA_UNIT (order-one parameters)
MODEL_NAMES = (
    "birn_physics",
    "mechanistic",
    "pinn",
    "semi_empirical",
    "neural_ode",
    "gru",
    "lstm",
)
# State at which per-cycle mechanism rates are compared across models (z = 0).
REFERENCE_STATE = {"T": T_REF, "Ic": 0.65, "Id": 0.75, "s": 0.05, "Q": 0.95, "E": 0.8}
_TINY = 1e-9


def arrhenius(temperature, ea_kj):
    return jnp.exp(-ea_kj * EA_SCALE * (1.0 / temperature - 1.0 / T_REF))


def cycle_hours(ic, idis):
    return 1.0 / ic + 1.0 / idis + REST_HOURS


def training_stats(cond: np.ndarray, q_obs: np.ndarray, eps_obs: np.ndarray) -> dict:
    """Generic data summaries used to initialise every model (training cells only)."""
    n_cycles = q_obs.shape[1]
    tail = max(1, n_cycles // 50)
    lli = float(np.clip(1.0 - q_obs[:, -tail:].mean(), 1e-3, 0.9))
    eps_mean = float(np.clip(eps_obs.mean(), 1e-6, 1e-1))
    ic = float(cond[:, 1].mean())
    dt = float(np.mean(cycle_hours(cond[:, 1], cond[:, 2])))
    q_mean = float(q_obs.mean())
    return {
        "lli": lli,
        "eps_mean": eps_mean,
        "ic": ic,
        "dt": dt,
        "n_cycles": n_cycles,
        "q_mean": q_mean,
    }


def _mechanism_scales(stats: dict) -> dict:
    """Equal split of the observed lithium loss between SEI and plating; the part of the mean
    inefficiency not explained by lithium loss is attributed to the parasitic reaction."""
    n = stats["n_cycles"]
    half = 0.5 * stats["lli"]
    k_s = ((S0 + half) ** 2 - S0**2) / (2.0 * stats["dt"] * n)
    k_p = half / (n * stats["ic"])
    q_par = max(stats["eps_mean"] - stats["lli"] / n, stats["eps_mean"] / 3.0)
    k_o = q_par * stats["ic"]
    return {"k_s": k_s, "k_p": k_p, "k_o": k_o}


def _perturb(key, base: dict, perturb: bool, log_keys, ea_keys) -> dict:
    if not perturb:
        return base
    out = dict(base)
    keys = jax.random.split(key, len(log_keys) + len(ea_keys))
    for k, name in zip(keys[: len(log_keys)], log_keys, strict=True):
        out[name] = base[name] + jax.random.normal(k, jnp.shape(base[name]))
    for k, name in zip(keys[len(log_keys) :], ea_keys, strict=True):
        out[name] = base[name] + 0.6 * jax.random.normal(k, jnp.shape(base[name]))
    return out


def _bookkeeping(q, s, d, e, d_sei, d_dead, q_ox, gamma):
    """One cycle of lithium and charge accounting shared by the state-space physical models."""
    loss = jnp.minimum(d_sei + d_dead, q)  # cannot lose more lithium than is cyclable
    q_d = q - loss
    eps = (loss + q_ox) / (q + q_ox)
    e_next = jnp.maximum(e - gamma * q_ox, 0.0)
    return q_d, eps, s + d_sei, d + d_dead, e_next


# ==================================================================== mechanistic (correct)
class MechanisticModel:
    """Conventional mechanistic model: the generator's rate-law forms with unknown constants."""

    name = "mechanistic"
    kind = "latent"
    latent_dim = 3

    def init(self, key, stats, perturb=False):
        sc = _mechanism_scales(stats)
        base = {
            "log_ks": jnp.log(sc["k_s"]),
            "Ea_s": jnp.asarray(1.0),
            "log_kp": jnp.log(sc["k_p"] / S_REF),
            "Ea_p": jnp.asarray(1.0),
            "alpha": jnp.asarray(1.0),
            "log_ko": jnp.log(sc["k_o"]),
            "Ea_o": jnp.asarray(1.0),
            "log_gamma": jnp.asarray(0.0),
        }
        base = {k: jnp.asarray(v, dtype=float) for k, v in base.items()}
        log_keys = ("log_ks", "log_kp", "log_ko")
        return _perturb(key, base, perturb, log_keys, ("Ea_s", "Ea_p", "Ea_o"))

    @staticmethod
    def true_parameters(true: dict) -> dict:
        return {
            "log_ks": jnp.log(jnp.asarray(true["k_s"])),
            "Ea_s": jnp.asarray(true["Ea_s"] / EA_UNIT),
            "log_kp": jnp.log(jnp.asarray(true["k_p"] / S_REF)),
            "Ea_p": jnp.asarray(true["Ea_p"] / EA_UNIT),
            "alpha": jnp.asarray(true["alpha"]),
            "log_ko": jnp.log(jnp.asarray(true["k_o"])),
            "Ea_o": jnp.asarray(true["Ea_o"] / EA_UNIT),
            "log_gamma": jnp.log(jnp.asarray(true["gamma"])),
        }

    def coefficients(self, th, z, cond):
        t, ic, idis = cond[0], cond[1], cond[2]
        c_s = jnp.exp(th["log_ks"] + z[0]) * arrhenius(t, EA_UNIT * th["Ea_s"])
        c_p = jnp.exp(th["log_kp"] + z[1]) * arrhenius(t, EA_UNIT * th["Ea_p"]) * ic ** th["alpha"]
        c_o = jnp.exp(th["log_ko"] + z[2]) * arrhenius(t, EA_UNIT * th["Ea_o"]) / ic
        return c_s, c_p, c_o, cycle_hours(ic, idis)

    def step(self, th, coeff, state):
        c_s, c_p, c_o, dt = coeff
        q, s, _, e = state
        d_sei = jnp.sqrt(s * s + 2.0 * c_s * dt) - s
        d_dead = c_p * s * q
        q_ox = c_o * e
        return d_sei, d_dead, q_ox

    def simulate(self, th, z, cond, n_cycles):
        coeff = self.coefficients(th, z, cond)
        gamma = jnp.exp(th["log_gamma"])

        def body(state, _):
            q, s, d, e = state
            d_sei, d_dead, q_ox = self.step(th, coeff, state)
            q_d, eps, s_n, d_n, e_n = _bookkeeping(q, s, d, e, d_sei, d_dead, q_ox, gamma)
            return (q_d, s_n, d_n, e_n), (q_d, eps, s_n, d_n, q_ox)

        init = (jnp.ones(()), jnp.asarray(S0), jnp.zeros(()), jnp.ones(()))
        _, (q, eps, s, d, ox) = jax.lax.scan(body, init, None, length=n_cycles)
        return {"Q": q, "eps": eps, "sei": s, "dead": d, "ox": ox}

    def reference_rates(self, th):
        r = REFERENCE_STATE
        cond = jnp.array([r["T"], r["Ic"], r["Id"]])
        coeff = self.coefficients(th, jnp.zeros(3), cond)
        return self.step(th, coeff, (r["Q"], r["s"], 0.0, r["E"]))

    def describe(self, th):
        rates = self.reference_rates(th)
        return {
            "Ea_s": float(EA_UNIT * th["Ea_s"]),
            "Ea_p": float(EA_UNIT * th["Ea_p"]),
            "Ea_o": float(EA_UNIT * th["Ea_o"]),
            "alpha": float(th["alpha"]),
            "gamma": float(jnp.exp(th["log_gamma"])),
            "rate_sei": float(rates[0]),
            "rate_plating": float(rates[1]),
            "rate_oxidation": float(rates[2]),
        }


# ======================================================================= BIRN-Physics (GMA)
_GMA_DRIVERS = ("s", "Q", "E", "Ic")
ORDER_BOUND = 3.0


def _order_from_raw(raw):
    return ORDER_BOUND * jnp.tanh(raw / ORDER_BOUND)


def _raw_from_order(order):
    return ORDER_BOUND * np.arctanh(np.asarray(order) / ORDER_BOUND)


# Generic initial kinetic orders: mass action in the consumed reactant only.
_GMA_INIT_ORDERS = {
    "sei": (0.0, 1.0, 0.0, 0.0),
    "plating": (0.0, 1.0, 0.0, 0.0),
    "oxidation": (0.0, 0.0, 1.0, 0.0),
}


class BIRNPhysicsModel:
    """BIRN-Physics as a reaction network with generalized-mass-action kinetics.

    Species: cyclable lithium ``Q``, SEI lithium ``s``, dead lithium ``D``, oxidizable
    electrolyte ``E``; reactions ``sei: Q -> s`` (continuous over the whole cycle),
    ``plating: Q -> D`` and ``oxidation: E -> products + charge`` (during charge). Lithium
    conservation ``Q + s + D = 1 + S0`` holds by construction.

    Rates (per hour for ``sei``, per cycle for the others) are generalized mass action,
    ``r_j = k_j A(T, Ea_j) exp(z_j) s^a_j1 Q^a_j2 E^a_j3 I_c^a_j4``, with every kinetic order
    learned. Justification: the power-law (S-system / generalized mass action) form is the
    first-order expansion of an unknown rate law in log space and reduces to mass action for
    integer orders; it lets the network learn rate laws while keeping stoichiometry and
    conservation exact. Orders are bounded to ``(-3, 3)`` (``3 tanh(raw / 3)``). The SEI is
    passivating: its order in ``s`` is ``a = -3 sigmoid(rho)`` in ``(-3, 0)``, i.e. the film
    never accelerates its own growth (less specific than the mechanistic model, which fixes
    ``a = -1``). Over one cycle the SEI equation ``ds/dt = c s^a`` (other factors held at
    their start-of-cycle values) is integrated exactly:
    ``s_next = (s^(1-a) + (1-a) c dt)^(1/(1-a))``.

    Added after calibration (D-0039): with unbounded orders the SEI order drifted towards 1
    and forecasts at unseen temperatures diverged (capacity of order 1e24).
    """

    name = "birn_physics"
    kind = "latent"
    latent_dim = 3

    def init(self, key, stats, perturb=False):
        sc = _mechanism_scales(stats)
        n, half = stats["n_cycles"], 0.5 * stats["lli"]
        q_par = sc["k_o"] / stats["ic"]
        # Initial laws (orders = mass action in the consumed reactant, SEI order a = 0):
        # ds/dt = k_s Q, dD = k_p Q, q = k_o E; prefactors give the same equal split of the
        # observed loss as for the other physical models.
        base = {
            "log_k": jnp.log(
                jnp.array(
                    [
                        half / (stats["dt"] * n * stats["q_mean"]),
                        half / (n * stats["q_mean"]),
                        q_par,
                    ]
                )
            ),
            "Ea": jnp.full((3,), 1.0),
            # orders: rows sei, plating, oxidation; columns s, Q, E, Ic (sei s-order via rho)
            "orders": jnp.asarray(
                _raw_from_order([_GMA_INIT_ORDERS[m] for m in ("sei", "plating", "oxidation")])
            ),
            "rho_sei": jnp.asarray(0.0),  # a = -1.5, the centre of the allowed range
            "log_gamma": jnp.asarray(0.0),
        }
        base = {k: jnp.asarray(v, dtype=float) for k, v in base.items()}
        return _perturb(key, base, perturb, ("log_k",), ("Ea",))

    def _sei_order(self, th):
        return -ORDER_BOUND * jax.nn.sigmoid(th["rho_sei"])

    def _log_drivers(self, s, q, e, ic):
        return jnp.stack(
            [
                jnp.log(jnp.maximum(s, _TINY)),
                jnp.log(jnp.maximum(q, _TINY)),
                jnp.log(jnp.maximum(e, _TINY)),
                jnp.log(ic),
            ]
        )

    def step(self, th, cond, z, state):
        t, ic, idis = cond[0], cond[1], cond[2]
        q, s, _, e = state
        log_a = th["log_k"] + z - EA_UNIT * th["Ea"] * EA_SCALE * (1.0 / t - 1.0 / T_REF)
        logs = self._log_drivers(s, q, e, ic)
        orders = _order_from_raw(th["orders"])
        # SEI: the s-dependence is integrated exactly; other drivers frozen over the cycle.
        a = self._sei_order(th)
        c_s = jnp.exp(log_a[0] + orders[0, 1:] @ logs[1:])
        one_minus_a = 1.0 - a
        s_safe = jnp.maximum(s, _TINY)
        s_next = (s_safe**one_minus_a + one_minus_a * c_s * cycle_hours(ic, idis)) ** (
            1.0 / one_minus_a
        )
        d_sei = s_next - s_safe
        d_dead = jnp.exp(log_a[1] + orders[1] @ logs)
        q_ox = jnp.exp(log_a[2] + orders[2] @ logs)
        return d_sei, d_dead, q_ox

    def simulate(self, th, z, cond, n_cycles):
        gamma = jnp.exp(th["log_gamma"])

        def body(state, _):
            q, s, d, e = state
            d_sei, d_dead, q_ox = self.step(th, cond, z, state)
            q_d, eps, s_n, d_n, e_n = _bookkeeping(q, s, d, e, d_sei, d_dead, q_ox, gamma)
            return (q_d, s_n, d_n, e_n), (q_d, eps, s_n, d_n, q_ox)

        init = (jnp.ones(()), jnp.asarray(S0), jnp.zeros(()), jnp.ones(()))
        _, (q, eps, s, d, ox) = jax.lax.scan(body, init, None, length=n_cycles)
        return {"Q": q, "eps": eps, "sei": s, "dead": d, "ox": ox}

    def reference_rates(self, th):
        r = REFERENCE_STATE
        cond = jnp.array([r["T"], r["Ic"], r["Id"]])
        return self.step(th, cond, jnp.zeros(3), (r["Q"], r["s"], 0.0, r["E"]))

    def describe(self, th):
        rates = self.reference_rates(th)
        orders = np.asarray(_order_from_raw(th["orders"])).copy()
        orders[0, 0] = float(self._sei_order(th))
        return {
            "Ea_s": float(EA_UNIT * th["Ea"][0]),
            "Ea_p": float(EA_UNIT * th["Ea"][1]),
            "Ea_o": float(EA_UNIT * th["Ea"][2]),
            "alpha": float(orders[1, 3]),
            "gamma": float(jnp.exp(th["log_gamma"])),
            "rate_sei": float(rates[0]),
            "rate_plating": float(rates[1]),
            "rate_oxidation": float(rates[2]),
            "orders": orders.tolist(),
        }

    @staticmethod
    def true_orders() -> np.ndarray:
        """Kinetic orders that reproduce the generator exactly (rows sei, plating, oxidation)."""
        return np.array([[-1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 2.0], [0.0, 0.0, 1.0, -1.0]])

    @staticmethod
    def true_parameters(true: dict) -> dict:
        """Raw parameters that reproduce the generator (``true`` = generator constants)."""
        orders = BIRNPhysicsModel.true_orders()
        return {
            "log_k": jnp.log(jnp.array([true["k_s"], true["k_p"] / S_REF, true["k_o"]])),
            "Ea": jnp.array([true["Ea_s"], true["Ea_p"], true["Ea_o"]]) / EA_UNIT,
            "orders": jnp.asarray(_raw_from_order(orders)),
            "rho_sei": jnp.log(jnp.asarray(0.5)),  # a = -3 sigmoid(rho) = -1
            "log_gamma": jnp.log(jnp.asarray(true["gamma"])),
        }


# ======================================================================== semi-empirical
class SemiEmpiricalModel:
    """Common semi-empirical ageing model (mis-specified on purpose).

    ``LLI(n) = A_s A(T,E_s) e^z_s t_n^zeta + A_p A(T,E_p) e^z_p I_c^alpha n`` with elapsed
    time ``t_n = n dt``, ``Q[n] = 1 - LLI(n)``; constant parasitic charge per cycle
    ``q = A_o A(T,E_o) e^z_o / I_c``. No coupling between mechanisms, no electrolyte depletion.
    """

    name = "semi_empirical"
    kind = "latent"
    latent_dim = 3

    def init(self, key, stats, perturb=False):
        sc = _mechanism_scales(stats)
        n, half = stats["n_cycles"], 0.5 * stats["lli"]
        base = {
            "log_As": jnp.log(half / (stats["dt"] * n) ** 0.5),
            "E_s": jnp.asarray(1.0),
            "logit_zeta": jnp.asarray(0.0),
            "log_Ap": jnp.log(sc["k_p"]),
            "E_p": jnp.asarray(1.0),
            "alpha": jnp.asarray(1.0),
            "log_Ao": jnp.log(sc["k_o"]),
            "E_o": jnp.asarray(1.0),
        }
        base = {k: jnp.asarray(v, dtype=float) for k, v in base.items()}
        return _perturb(key, base, perturb, ("log_As", "log_Ap", "log_Ao"), ("E_s", "E_p", "E_o"))

    def simulate(self, th, z, cond, n_cycles):
        t, ic, idis = cond[0], cond[1], cond[2]
        n = jnp.arange(0, n_cycles + 1, dtype=float)
        zeta = jax.nn.sigmoid(th["logit_zeta"])
        hours = n * cycle_hours(ic, idis)
        lli_s = jnp.exp(th["log_As"] + z[0]) * arrhenius(t, EA_UNIT * th["E_s"]) * hours**zeta
        lli_p = (
            jnp.exp(th["log_Ap"] + z[1]) * arrhenius(t, EA_UNIT * th["E_p"]) * ic ** th["alpha"] * n
        )
        q_ox = jnp.exp(th["log_Ao"] + z[2]) * arrhenius(t, EA_UNIT * th["E_o"]) / ic
        lli = lli_s + lli_p
        q = 1.0 - lli
        loss = jnp.diff(lli)
        eps = (loss + q_ox) / (q[:-1] + q_ox)
        return {
            "Q": q[1:],
            "eps": eps,
            "sei": S0 + lli_s[1:],
            "dead": lli_p[1:],
            "ox": jnp.full((n_cycles,), q_ox),
        }

    def describe(self, th):
        return {
            "Ea_s": float(EA_UNIT * th["E_s"]),
            "Ea_p": float(EA_UNIT * th["E_p"]),
            "Ea_o": float(EA_UNIT * th["E_o"]),
            "alpha": float(th["alpha"]),
            "zeta": float(jax.nn.sigmoid(th["logit_zeta"])),
        }


# ============================================================================ neural ODE
def _condition_features(cond):
    return jnp.array([(cond[0] - T_REF) / 10.0, cond[1], cond[2]])


class NeuralODEModel:
    """Latent neural ODE in cycle number (explicit Euler, one step per cycle).

    ``h[0] = 0``, ``h[n] = h[n-1] + 0.01 MLP(h[n-1], c, z)``; ``Q[n] = 1 + w . h[n]``;
    ``eps[n] = 1e-4 (v . [h[n], c] + b)``. No physical structure.
    """

    name = "neural_ode"
    kind = "latent"
    latent_dim = 3

    def __init__(self, state_dim=4, width=32):
        self.state_dim, self.width = state_dim, width
        self._static = None

    def init(self, key, stats, perturb=False):
        del perturb
        k_mlp, k_w, k_v = jax.random.split(key, 3)
        mlp = eqx.nn.MLP(
            self.state_dim + 6, self.state_dim, self.width, 2, activation=jnp.tanh, key=k_mlp
        )
        arrays, static = eqx.partition(mlp, eqx.is_array)
        self._static = static
        return {
            "mlp": arrays,
            "w": -0.1 * jnp.abs(jax.random.normal(k_w, (self.state_dim,))),
            "v": 0.1 * jax.random.normal(k_v, (self.state_dim + 3,)),
            "b": jnp.asarray(stats["eps_mean"] / 1e-4),
        }

    def simulate(self, th, z, cond, n_cycles):
        mlp = eqx.combine(th["mlp"], self._static)
        c = _condition_features(cond)

        def body(h, _):
            h = h + 0.01 * mlp(jnp.concatenate([h, c, z]))
            return h, h

        _, hs = jax.lax.scan(body, jnp.zeros(self.state_dim), None, length=n_cycles)
        q = 1.0 + hs @ th["w"]
        eps = 1e-4 * (
            jnp.concatenate([hs, jnp.broadcast_to(c, (n_cycles, 3))], axis=1) @ th["v"] + th["b"]
        )
        return {"Q": q, "eps": eps}

    def describe(self, th):
        return {}


# ================================================================================= PINN
class PINNModel:
    """Physics-informed neural network with the mechanistic model's equations (inverse PINN).

    A network ``N_phi(tau, c, z)`` with ``tau = n / N`` represents the states; initial
    conditions and lithium conservation are built in:
    ``s = S0 + 0.2 tau softplus(o1)``, ``D = 0.2 tau softplus(o2)``, ``E = 1 - tau sigmoid(o3)``,
    ``Q = 1 + S0 - s - D``. Observations: ``Q[n] = Q(n/N)``; per-cycle lithium loss from the
    network at consecutive cycles, oxidation charge from the rate law, ``eps`` as in the
    generator's bookkeeping. Physics residuals of the mechanistic equations (continuous form,
    derivatives by forward-mode autodiff) are evaluated at every cycle and penalised; the
    mechanistic parameters are learned jointly with the network.
    """

    name = "pinn"
    kind = "latent"
    latent_dim = 3
    residual_scale = 1e-4  # per-cycle change used to normalise the residuals

    def __init__(self, width=32):
        self.width = width
        self.mech = MechanisticModel()
        self._static = None

    def init(self, key, stats, perturb=False):
        k_mech, k_net = jax.random.split(key)
        net = eqx.nn.MLP(7, 3, self.width, 2, activation=jnp.tanh, key=k_net)
        arrays, static = eqx.partition(net, eqx.is_array)
        self._static = static
        return {"mech": self.mech.init(k_mech, stats, perturb), "net": arrays}

    def _states(self, net_arrays, tau, cond, z):
        net = eqx.combine(net_arrays, self._static)
        x = jnp.concatenate([jnp.reshape(tau, (1,)), _condition_features(cond), z])
        o = net(x)
        s = S0 + 0.2 * tau * jax.nn.softplus(o[0])
        d = 0.2 * tau * jax.nn.softplus(o[1])
        e = 1.0 - tau * jax.nn.sigmoid(o[2])
        return jnp.stack([s, d, e])

    def simulate(self, th, z, cond, n_cycles):
        taus = jnp.arange(0, n_cycles + 1) / n_cycles
        states = jax.vmap(lambda tau: self._states(th["net"], tau, cond, z))(taus)
        s, d, e = states[:, 0], states[:, 1], states[:, 2]
        q = 1.0 + S0 - s - d
        _, _, c_o, _ = self.mech.coefficients(th["mech"], z, cond)
        q_ox = c_o * e[:-1]
        loss = jnp.diff(s + d)
        eps = (loss + q_ox) / (q[:-1] + q_ox)
        return {"Q": q[1:], "eps": eps, "sei": s[1:], "dead": d[1:], "ox": q_ox}

    def residuals(self, th, z, cond, n_cycles):
        """Normalised residuals ``(N + 1, 3)`` of the mechanistic ODEs in cycle number."""
        taus = jnp.arange(0, n_cycles + 1) / n_cycles
        c_s, c_p, c_o, dt = self.mech.coefficients(th["mech"], z, cond)
        gamma = jnp.exp(th["mech"]["log_gamma"])

        def at(tau):
            states, rates = jax.jvp(
                lambda t: self._states(th["net"], t, cond, z), (tau,), (jnp.ones_like(tau),)
            )
            s, d, e = states[0], states[1], states[2]
            q = 1.0 + S0 - s - d
            per_cycle = rates / n_cycles
            r_s = per_cycle[0] - c_s * dt / s
            r_d = per_cycle[1] - c_p * s * q
            r_e = per_cycle[2] + gamma * c_o * e
            return jnp.stack([r_s, r_d, r_e]) / self.residual_scale

        return jax.vmap(at)(taus)

    def describe(self, th):
        return self.mech.describe(th["mech"])


# ======================================================================= recurrent models
class RecurrentModel:
    """GRU or LSTM reading conditions, cycle index and the lagged context observations.

    Input at cycle ``n``: ``[(T - T_REF)/10, I_c, I_d, n/N, m (Q[n-1] - 1)/0.1,
    m eps[n-1]/1e-4, m]`` with ``m = 1`` while ``n - 1`` is a context cycle (``Q[0] = 1,
    eps[0] = 0``). Outputs ``Q[n] = 1 + 0.1 o1`` and ``eps[n] = 1e-4 o2``.
    """

    kind = "sequence"
    latent_dim = 0

    def __init__(self, cell: str, hidden=32):
        if cell not in ("gru", "lstm"):
            raise ValueError(cell)
        self.name, self.cell, self.hidden = cell, cell, hidden
        self._static = None

    def init(self, key, stats, perturb=False):
        del perturb
        k_cell, k_head = jax.random.split(key)
        maker = eqx.nn.GRUCell if self.cell == "gru" else eqx.nn.LSTMCell
        cell = maker(7, self.hidden, key=k_cell)
        arrays, static = eqx.partition(cell, eqx.is_array)
        self._static = static
        head = 0.1 * jax.random.normal(k_head, (self.hidden, 2)) / np.sqrt(self.hidden)
        bias = jnp.array([(stats["q_mean"] - 1.0) / 0.1, stats["eps_mean"] / 1e-4])
        return {"cell": arrays, "head": head, "bias": bias}

    def predict(self, th, cond, obs, mask):
        """``obs`` (N, 2) observed (Q, eps); ``mask`` (N,) 1 for context cycles."""
        n_cycles = obs.shape[0]
        cell = eqx.combine(th["cell"], self._static)
        prev_obs = jnp.concatenate([jnp.array([[1.0, 0.0]]), obs[:-1]], axis=0)
        prev_mask = jnp.concatenate([jnp.ones(1), mask[:-1]])
        c = _condition_features(cond)
        inputs = jnp.concatenate(
            [
                jnp.broadcast_to(c, (n_cycles, 3)),
                (jnp.arange(1, n_cycles + 1) / n_cycles)[:, None],
                (prev_mask * (prev_obs[:, 0] - 1.0) / 0.1)[:, None],
                (prev_mask * prev_obs[:, 1] / 1e-4)[:, None],
                prev_mask[:, None],
            ],
            axis=1,
        )
        if self.cell == "gru":
            h0 = jnp.zeros(self.hidden)
        else:
            h0 = (jnp.zeros(self.hidden), jnp.zeros(self.hidden))

        def body(h, x):
            h = cell(x, h)
            out = h if self.cell == "gru" else h[0]
            return h, out

        _, hs = jax.lax.scan(body, h0, inputs)
        o = hs @ th["head"] + th["bias"]
        return {"Q": 1.0 + 0.1 * o[:, 0], "eps": 1e-4 * o[:, 1]}

    def describe(self, th):
        return {}


def make_model(name: str):
    return {
        "birn_physics": BIRNPhysicsModel,
        "mechanistic": MechanisticModel,
        "semi_empirical": SemiEmpiricalModel,
        "pinn": PINNModel,
        "neural_ode": NeuralODEModel,
        "gru": lambda: RecurrentModel("gru"),
        "lstm": lambda: RecurrentModel("lstm"),
    }[name]()
