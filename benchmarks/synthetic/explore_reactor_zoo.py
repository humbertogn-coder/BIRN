"""Exploratory screening of reactor families as chemical reservoirs (explore-reactor-zoo-v1).

EXPLORATORY, not confirmatory: one a-priori parameter choice per family, fixed random
kinetics, closed-form ridge readout on 32 features, three seeds. It asks which reactor
*types* give useful temporal features, at equal state count, compared with a standard echo
state network and an ideal tapped delay line.

Families (32 states each; input u_n is held constant over each unit interval):

  cstr_chain        8 CSTRs x memory motif, every tank fed, directed chain (Phase 3 design)
  cstr_parallel     8 CSTRs x memory motif, no coupling
  pfr_inert         32 tanks in series, inert tracer, feed at the inlet only (delay line)
  pfr_motif         8 tanks in series x memory motif, feed at the inlet only
  pfr_recycle       pfr_motif with half of the outlet recycled to the inlet
  brusselator       8 CSTRs x Brusselator (A, B, X, Y); the input modulates the feed of B
  exothermic        16 non-isothermal CSTRs (concentration, temperature), Arrhenius kinetics
  mixed             16 inert tanks in series + 4 parallel memory-motif CSTRs
  pfr_mixer         POST HOC (added after the first screening): 14 inert tanks in series +
                    6 mixer CSTRs (A, B, P) in which the fresh feed (A) reacts with a
                    delayed side stream tapped from the line (B): A + B -> P
  esn               32-unit tanh echo state network (reference reservoir, not chemical)
  lags              the last 32 inputs (ideal tapped delay line; linear reference)

Usage (repository root)::

    python benchmarks/synthetic/explore_reactor_zoo.py --part run
    python benchmarks/synthetic/explore_reactor_zoo.py --part summary
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from birn import (  # noqa: E402
    CompartmentNetwork,
    NetworkParameters,
    ReactionNetwork,
    SolverConfig,
    motifs,
    topology,
)
from birn.kinetics import mass_action_rates  # noqa: E402
from birn.metrics import mse, nrmse  # noqa: E402
from birn.network import SequenceReactorModel, log_uniform  # noqa: E402
from birn.provenance import run_metadata, write_manifest  # noqa: E402
from birn.reactors import make_vector_field  # noqa: E402
from birn.readout import ridge_fit, ridge_predict  # noqa: E402
from birn.solvers import solve  # noqa: E402
from birn.tasks import delay_task, narma10  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "artifacts" / "explore_reactor_zoo"
SOLVER = SolverConfig(method="tsit5", rtol=1e-7, atol=1e-9, max_steps=20000, throw=False)
SEEDS = (0, 1, 2)
LAMBDAS = (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2)
WASHOUT = 100
LENGTHS = {"train": 4000, "val": 1000, "test": 2000}
TASKS = {  # name -> (generator, data seeds); delay tasks share the same inputs
    "delay3": (lambda n, s: delay_task(n, 3, s), {"train": 301, "val": 302, "test": 303}),
    "delay10": (lambda n, s: delay_task(n, 10, s), {"train": 301, "val": 302, "test": 303}),
    "narma10": (narma10, {"train": 401, "val": 402, "test": 403}),
}
FAMILIES = (
    "cstr_chain",
    "cstr_parallel",
    "pfr_inert",
    "pfr_motif",
    "pfr_recycle",
    "brusselator",
    "exothermic",
    "mixed",
    "pfr_mixer",
    "esn",
    "lags",
)
MOTIF = motifs.memory_motif()
S_MOTIF = jnp.asarray(MOTIF.stoichiometric_matrix, dtype=float)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def run_ode(vector_field, state0, inputs, args):
    """Integrate over unit intervals with piecewise-constant input; return end states."""
    ts = jnp.array([0.0, 1.0])

    def body(state, u):
        result = solve(vector_field, state, ts, (args, u), SOLVER)
        state = jnp.where(result.success, result.ys[-1], jnp.nan)
        return state, state.reshape(-1)

    _, features = jax.lax.scan(body, state0, inputs[:, 0])
    return features


# ---------------------------------------------------------------------------- tanks in series
def tanks_in_series(key, n_tanks: int, reactive: bool, recycle: float, tau_range):
    """Convective chain: tank k receives the outlet of tank k-1; only the inlet is fed."""
    k_tau, k_rates, k_gain = jax.random.split(key, 3)
    tau = log_uniform(k_tau, (n_tanks,), *tau_range)
    n_species = 4 if reactive else 1
    args = {
        "tau": tau,
        "gain": jax.random.uniform(k_gain, (), minval=0.5, maxval=1.5),
        "rates": log_uniform(k_rates, (n_tanks, 6), 0.1, 10.0),
    }

    def field(t, c, packed):
        del t
        a, u = packed
        feed = jnp.zeros(n_species).at[0].set(0.1 + a["gain"] * u)
        inlet = (1.0 - recycle) * feed + recycle * c[-1]
        upstream = jnp.concatenate([inlet[None, :], c[:-1]], axis=0)
        dc = (upstream - c) / a["tau"][:, None]
        if reactive:
            dc = dc + mass_action_rates(c, a["rates"], MOTIF.reactant_orders) @ S_MOTIF.T
        return dc

    return field, jnp.zeros((n_tanks, n_species)), args


# ---------------------------------------------------------------------------- delay line + mixers
def pfr_mixer(key, n_line: int = 14, n_mixers: int = 6):
    """Inert delay line whose side streams react with the fresh feed in small CSTRs.

    Mixer m is fed with fresh A (concentration set by the current input) and with B at the
    concentration of line tank ``tap[m]``; ``A + B -> P`` (mass action) makes ``P`` roughly
    proportional to the product of the current and a delayed input.
    """
    k_tau, k_rate, k_gain = jax.random.split(key, 3)
    taps = jnp.asarray(np.linspace(1, n_line - 1, n_mixers).round().astype(int))
    args = {
        "tau": log_uniform(k_tau, (n_line,), 0.65, 0.85),
        "k": log_uniform(k_rate, (n_mixers,), 1.0, 5.0),
        "gain": jax.random.uniform(k_gain, (), minval=0.8, maxval=1.2),
    }
    tau_mixer = 0.3

    def field(t, state, packed):
        del t
        a, u = packed
        line, mix = state[:n_line], state[n_line:].reshape(n_mixers, 3)
        feed = 0.1 + a["gain"] * u
        upstream = jnp.concatenate([jnp.reshape(feed, (1,)), line[:-1]])
        d_line = (upstream - line) / a["tau"]
        rate = a["k"] * mix[:, 0] * mix[:, 1]
        d_a = (feed - mix[:, 0]) / tau_mixer - rate
        d_b = (line[taps] - mix[:, 1]) / tau_mixer - rate
        d_p = rate - mix[:, 2] / tau_mixer
        return jnp.concatenate([d_line, jnp.stack([d_a, d_b, d_p], axis=1).reshape(-1)])

    return field, jnp.zeros(n_line + 3 * n_mixers), args


# ---------------------------------------------------------------------------- Brusselator
BRUSSELATOR = ReactionNetwork.from_dicts(
    ["A", "B", "X", "Y"],
    [
        ({"A": 1}, {"X": 1}),
        ({"X": 2, "Y": 1}, {"X": 3}),
        ({"B": 1, "X": 1}, {"Y": 1}),
        ({"X": 1}, {}),
    ],
)


def brusselator(key, n_tanks: int = 8):
    """CSTRs with the Brusselator scheme; the input raises the feed of B across the
    oscillation threshold (B > 1 + A^2 for unit rate constants in the batch limit)."""
    k_tau, k_base, k_gain = jax.random.split(key, 3)
    network = CompartmentNetwork(BRUSSELATOR, n_tanks, throughflow=True)
    core = make_vector_field(network)
    args = {
        "flow": 1.0 / log_uniform(k_tau, (n_tanks,), 2.0, 10.0),
        "base": jax.random.uniform(k_base, (n_tanks,), minval=1.0, maxval=2.5),
        "gain": jax.random.uniform(k_gain, (n_tanks,), minval=0.5, maxval=2.0),
    }

    def field(t, n, packed):
        a, u = packed
        feed = jnp.zeros((n_tanks, 4)).at[:, 0].set(1.0).at[:, 1].set(a["base"] + a["gain"] * u)
        params = NetworkParameters(
            rate_constants=jnp.ones(4), flow_rate=a["flow"], feed_concentration=feed
        )
        return core(t, n, params)

    return field, jnp.zeros((n_tanks, 4)).at[:, 2].set(1.0).at[:, 3].set(1.0), args


# ---------------------------------------------------------------------------- exothermic CSTR
def exothermic(key, n_tanks: int = 16):
    """Dimensionless first-order exothermic CSTR (concentration c, temperature rise theta):

    dc/dt     = [(c_in(u) - c) - Da c exp(theta / (1 + theta / gamma))] / tau
    dtheta/dt = [-(1 + beta) theta + B Da c exp(theta / (1 + theta / gamma))] / tau
    """
    keys = jax.random.split(key, 5)
    args = {
        "tau": log_uniform(keys[0], (n_tanks,), 1.0, 10.0),
        "da": jax.random.uniform(keys[1], (n_tanks,), minval=0.03, maxval=0.12),
        "b": jax.random.uniform(keys[2], (n_tanks,), minval=4.0, maxval=10.0),
        "beta": jax.random.uniform(keys[3], (n_tanks,), minval=0.5, maxval=2.0),
        "gain": jax.random.uniform(keys[4], (n_tanks,), minval=0.5, maxval=1.5),
    }

    def field(t, state, packed):
        del t
        a, u = packed
        c, theta = state[:, 0], state[:, 1]
        rate = a["da"] * c * jnp.exp(theta / (1.0 + theta / 20.0))
        dc = ((0.5 + a["gain"] * u) - c - rate) / a["tau"]
        dtheta = (-(1.0 + a["beta"]) * theta + a["b"] * rate) / a["tau"]
        return jnp.stack([dc, dtheta], axis=1)

    return field, jnp.zeros((n_tanks, 2)), args


# ---------------------------------------------------------------------------- feature builders
def cstr_network_features(seed: int, coupled: bool, n_tanks: int, inputs):
    edges = topology.chain(n_tanks, directed=True) if coupled else None
    network = CompartmentNetwork(MOTIF, n_tanks, directed_edges=edges, throughflow=True)
    model = SequenceReactorModel(network, n_inputs=1, solver=SOLVER)
    params = model.init(jax.random.PRNGKey(seed))
    return model.apply(params, inputs)[1].reshape(inputs.shape[0], -1)


def ode_features(builder, seed: int, inputs, **kwargs):
    field, state0, args = builder(jax.random.PRNGKey(seed), **kwargs)
    return run_ode(field, state0, inputs, args)


def esn_features(seed: int, inputs, n_units: int = 32, radius: float = 0.9):
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((n_units, n_units))
    w *= radius / np.max(np.abs(np.linalg.eigvals(w)))
    w_in, bias = rng.uniform(-1, 1, n_units), rng.uniform(-0.5, 0.5, n_units)
    h = np.zeros(n_units)
    out = np.zeros((inputs.shape[0], n_units))
    for i, u in enumerate(np.asarray(inputs[:, 0])):
        h = np.tanh(w @ h + w_in * u + bias)
        out[i] = h
    return jnp.asarray(out)


def lag_features(inputs, n_lags: int = 32):
    u = np.asarray(inputs[:, 0])
    out = np.zeros((u.size, n_lags))
    for k in range(n_lags):
        out[k:, k] = u[: u.size - k]
    return jnp.asarray(out)


def features_for(family: str, seed: int, inputs):
    if family == "cstr_chain":
        return cstr_network_features(seed, True, 8, inputs)
    if family == "cstr_parallel":
        return cstr_network_features(seed, False, 8, inputs)
    if family == "pfr_inert":
        return ode_features(
            tanks_in_series,
            seed,
            inputs,
            n_tanks=32,
            reactive=False,
            recycle=0.0,
            tau_range=(0.3, 0.45),
        )
    if family == "pfr_motif":
        return ode_features(
            tanks_in_series,
            seed,
            inputs,
            n_tanks=8,
            reactive=True,
            recycle=0.0,
            tau_range=(0.5, 2.0),
        )
    if family == "pfr_recycle":
        return ode_features(
            tanks_in_series,
            seed,
            inputs,
            n_tanks=8,
            reactive=True,
            recycle=0.5,
            tau_range=(0.5, 2.0),
        )
    if family == "brusselator":
        return ode_features(brusselator, seed, inputs)
    if family == "exothermic":
        return ode_features(exothermic, seed, inputs)
    if family == "mixed":
        line = ode_features(
            tanks_in_series,
            seed,
            inputs,
            n_tanks=16,
            reactive=False,
            recycle=0.0,
            tau_range=(0.3, 0.45),
        )
        return jnp.concatenate([line, cstr_network_features(seed, False, 4, inputs)], axis=1)
    if family == "pfr_mixer":
        return ode_features(pfr_mixer, seed, inputs)
    if family == "esn":
        return esn_features(seed, inputs)
    if family == "lags":
        return lag_features(inputs)
    raise ValueError(family)


# ---------------------------------------------------------------------------- driver
def evaluate(features: dict, targets: dict) -> dict:
    f = {s: features[s][WASHOUT:] for s in features}
    y = {s: jnp.asarray(targets[s])[WASHOUT:] for s in targets}
    if not all(bool(jnp.all(jnp.isfinite(v))) for v in f.values()):
        return {"failed": True}
    best = None
    for lam in LAMBDAS:
        fitted = ridge_fit(f["train"], y["train"], lam)
        val = float(mse(y["val"], ridge_predict(fitted, f["val"])))
        if best is None or val < best[0]:
            best = (val, lam, fitted)
    _, lam, fitted = best
    return {
        "failed": False,
        "lambda": lam,
        "nrmse": float(nrmse(y["test"], ridge_predict(fitted, f["test"]))),
        "val_nrmse": float(nrmse(y["val"], ridge_predict(fitted, f["val"]))),
    }


def run(only: str | None = None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    metadata = run_metadata(REPO)
    write_manifest(
        OUT / "manifest.json",
        metadata=metadata,
        config={
            "seeds": SEEDS,
            "lambdas": LAMBDAS,
            "washout": WASHOUT,
            "lengths": LENGTHS,
            "solver": SOLVER.__dict__,
            "families": FAMILIES,
        },
    )
    log(f"start at git {metadata['git']['sha'][:10]} dirty={metadata['git']['dirty']}")
    data = {}
    for task, (generator, seeds) in TASKS.items():
        data[task] = {s: generator(LENGTHS[s], seeds[s]) for s in LENGTHS}
    input_sets = {"uniform01": "delay3", "uniform005": "narma10"}  # distinct input distributions
    rows = []
    if only is not None:  # append one family to existing results
        rows = [r for r in json.loads((OUT / "results.json").read_text()) if r["family"] != only]
    for family in FAMILIES if only is None else (only,):
        for seed in SEEDS if family != "lags" else (0,):
            t0 = time.perf_counter()
            feats = {}
            for name, task in input_sets.items():
                feats[name] = {
                    s: features_for(family, seed, jnp.asarray(data[task][s][0])) for s in LENGTHS
                }
            elapsed = time.perf_counter() - t0
            for task in TASKS:
                source = "uniform005" if task == "narma10" else "uniform01"
                result = evaluate(feats[source], {s: data[task][s][1] for s in LENGTHS})
                rows.append(
                    {
                        "family": family,
                        "seed": seed,
                        "task": task,
                        "feature_time_s": elapsed,
                        **result,
                    }
                )
            shown = {r["task"]: round(r.get("nrmse", float("nan")), 4) for r in rows[-3:]}
            log(f"{family} seed{seed}: {shown} ({elapsed:.0f}s)")
            (OUT / "results.json").write_text(json.dumps(rows, indent=1) + "\n")
    log("done")


def summarize() -> None:
    rows = json.loads((OUT / "results.json").read_text())
    summary = {}
    for task in TASKS:
        summary[task] = {}
        for family in FAMILIES:
            values = [
                r["nrmse"]
                for r in rows
                if r["family"] == family and r["task"] == task and not r["failed"]
            ]
            failed = sum(r["failed"] for r in rows if r["family"] == family and r["task"] == task)
            if values:
                summary[task][family] = {
                    "mean": float(np.mean(values)),
                    "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                    "n": len(values),
                    "failed": int(failed),
                }
    write_manifest(OUT / "summary.json", summary=summary)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"esn": "#00b894", "lags": "#666666"}
    titles = {"delay3": "Delay-3", "delay10": "Delay-10", "narma10": "NARMA-10"}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), dpi=150, sharey=True)
    order = sorted(FAMILIES, key=lambda f: summary["narma10"].get(f, {"mean": 9})["mean"])
    for ax, task in zip(axes, TASKS, strict=True):
        for y, family in enumerate(order):
            stats = summary[task].get(family)
            if stats is None:
                continue
            color = colors.get(family, "#257de0")
            ax.barh(
                y,
                stats["mean"],
                xerr=stats["sd"],
                color=color,
                alpha=0.85,
                height=0.65,
                error_kw={"elinewidth": 1, "ecolor": "#191919"},
            )
            ax.text(
                stats["mean"] + stats["sd"], y, f"  {stats['mean']:.3f}", va="center", fontsize=7
            )
        ax.set_yticks(range(len(order)), order, fontsize=8)
        ax.set_xlim(0, 1.15)
        ax.set_xlabel("test NRMSE (lower is better)")
        ax.set_title(titles[task], loc="left", fontsize=10, color="#191919")
        ax.grid(True, axis="x", color="#e6e6e6")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors="#666666", labelsize=8)
    axes[0].invert_yaxis()
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=c, label=lab)
        for lab, c in (
            ("chemical reactor reservoirs", "#257de0"),
            ("echo state network", "#00b894"),
            ("last 32 inputs (linear)", "#666666"),
        )
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.suptitle(
        "explore-reactor-zoo-v1 — fixed random reactors, 32 features, ridge readout "
        "(exploratory; mean ± SD, 3 seeds)",
        x=0.01,
        ha="left",
        fontsize=10,
        color="#191919",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / "explore_reactor_zoo.png", facecolor="white")
    plt.close(fig)
    for task in TASKS:
        ranked = sorted(summary[task].items(), key=lambda kv: kv[1]["mean"])
        log(f"{task}: " + ", ".join(f"{f} {s['mean']:.3f}±{s['sd']:.3f}" for f, s in ranked))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["run", "summary"], required=True)
    parser.add_argument("--only", choices=FAMILIES, default=None)
    cli = parser.parse_args()
    if cli.part == "run":
        run(cli.only)
    else:
        summarize()
