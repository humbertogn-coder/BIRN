"""Phase 1 reference checks: analytic errors, convergence, conservation and gradients.

Runs in float64 on CPU and writes to ``artifacts/phase1/``:

* ``metrics.json`` — every number reported in docs/STATUS.md
* ``manifest.json`` — Git SHA, versions, hardware, precision, configuration
* ``phase1_reference_checks.png`` — verification figure

Usage (repository root)::

    python examples/phase1_reference_checks.py
"""

from __future__ import annotations

import itertools
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import matplotlib  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
from jax.flatten_util import ravel_pytree  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from birn import (  # noqa: E402
    CompartmentNetwork,
    NetworkParameters,
    ReactionNetwork,
    SolverConfig,
    batch_reactor,
    conservation_residual,
    cstr,
    inverse_positive,
    motifs,
    positive,
    simulate,
    species_balance_residual,
    topology,
)
from birn.provenance import run_metadata, write_manifest  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "artifacts" / "phase1"
TIGHT = SolverConfig(method="tsit5", rtol=1e-10, atol=1e-12)
SEED = 0

# Reference palette (dataviz skill, light mode; validated for adjacent pairs).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


def timed(fn, *args):
    """Return (result, first_call_seconds, second_call_seconds) for a jitted function."""
    start = time.perf_counter()
    result = jax.block_until_ready(fn(*args))
    first = time.perf_counter() - start
    start = time.perf_counter()
    jax.block_until_ready(fn(*args))
    return result, first, time.perf_counter() - start


def first_order_errors():
    k, ts = 1.3, jnp.linspace(0.0, 4.0, 41)
    exact = np.exp(-k * np.asarray(ts))
    network = batch_reactor(motifs.first_order_decay())
    rows = {}
    configs = {
        "tsit5": TIGHT,
        "dopri5": SolverConfig(method="dopri5", rtol=1e-10, atol=1e-12),
        "kvaerno5": SolverConfig(method="kvaerno5", rtol=1e-10, atol=1e-12),
        "rk4_200_substeps": SolverConfig(method="rk4", rk4_substeps=200),
    }
    for name, config in configs.items():
        run = jax.jit(
            lambda kk, config=config: simulate(
                network, NetworkParameters(kk), jnp.array([1.0, 0.0]), ts, config
            )
        )
        traj, first, second = timed(run, jnp.array([k]))
        rows[name] = {
            "max_abs_error_A": float(np.max(np.abs(traj.concentrations[:, 0, 0] - exact))),
            "max_abs_error_B": float(np.max(np.abs(traj.concentrations[:, 0, 1] - (1 - exact)))),
            "num_steps": int(traj.num_steps),
            "compile_plus_run_s": first,
            "run_s": second,
        }
    return rows


def rk4_convergence():
    k, horizon = 1.5, 2.0
    network = batch_reactor(motifs.first_order_decay())
    params = NetworkParameters(jnp.array([k]))
    substeps = [4, 8, 16, 32, 64, 128]
    errors = []
    for n in substeps:
        traj = simulate(
            network,
            params,
            [1.0, 0.0],
            jnp.array([0.0, horizon]),
            SolverConfig("rk4", rk4_substeps=n),
        )
        errors.append(abs(float(traj.concentrations[-1, 0, 0]) - np.exp(-k * horizon)))
    errors = np.array(errors)
    return {
        "k": k,
        "horizon": horizon,
        "substeps": substeps,
        "step_size": [horizon / n for n in substeps],
        "abs_error": errors.tolist(),
        "observed_order": np.log2(errors[:-1] / errors[1:]).tolist(),
    }


def bimolecular_and_cstr():
    k, a0, b0, ts = 2.0, 1.0, 0.6, jnp.linspace(0.0, 5.0, 51)
    t = np.asarray(ts)
    d = b0 - a0
    exact_a = d * a0 / (b0 * np.exp(k * d * t) - a0)
    traj = simulate(
        batch_reactor(motifs.bimolecular()),
        NetworkParameters(jnp.array([k])),
        [a0, b0, 0.0],
        ts,
        TIGHT,
    )
    moieties = jnp.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
    bimolecular = {
        "max_abs_error_A": float(np.max(np.abs(traj.concentrations[:, 0, 0] - exact_a))),
        "moiety_residual": float(conservation_residual(traj, moieties)),
    }
    volume, flow, kc = 2.0, 0.5, 0.8
    dil = flow / volume
    ts = jnp.linspace(0.0, 150.0, 151)
    t = np.asarray(ts)
    traj = simulate(
        cstr(motifs.first_order_decay(), volume=volume),
        NetworkParameters(
            jnp.array([kc]), flow_rate=jnp.array([flow]), feed_concentration=jnp.array([1.5, 0.0])
        ),
        [0.2, 0.3],
        ts,
        TIGHT,
    )
    a_ss = dil * 1.5 / (dil + kc)
    exact_a = a_ss + (0.2 - a_ss) * np.exp(-(dil + kc) * t)
    exact_b = 1.5 + (0.5 - 1.5) * np.exp(-dil * t) - exact_a
    cstr_metrics = {
        "max_abs_error_A": float(np.max(np.abs(traj.concentrations[:, 0, 0] - exact_a))),
        "max_abs_error_B": float(np.max(np.abs(traj.concentrations[:, 0, 1] - exact_b))),
        "steady_state_analytic": [a_ss, kc * a_ss / dil],
        "state_at_t150": np.asarray(traj.concentrations[-1, 0]).tolist(),
    }
    return bimolecular, cstr_metrics


def two_compartment():
    v1, v2, g = 1.0, 3.0, 0.7
    network = CompartmentNetwork(
        ReactionNetwork.inert(["X"]), 2, volumes=[v1, v2], passive_edges=topology.chain(2)
    )
    params = NetworkParameters(jnp.zeros(0), passive_conductance=jnp.array([[g]]))
    ts = jnp.linspace(0.0, 6.0, 25)
    traj = simulate(network, params, jnp.array([[2.0], [0.4]]), ts, TIGHT)
    t_fine = np.linspace(0.0, 6.0, 300)
    c_eq = (v1 * 2.0 + v2 * 0.4) / (v1 + v2)
    lam = g * (1 / v1 + 1 / v2)

    def exact(t):
        delta = 1.6 * np.exp(-lam * t)
        return c_eq + v2 / (v1 + v2) * delta, c_eq - v1 / (v1 + v2) * delta

    e1, e2 = exact(np.asarray(ts))
    metrics = {
        "max_abs_error": float(
            max(
                np.max(np.abs(traj.concentrations[:, 0, 0] - e1)),
                np.max(np.abs(traj.concentrations[:, 1, 0] - e2)),
            )
        ),
        "total_amount_residual": float(conservation_residual(traj, jnp.ones(1))),
        "equilibrium_concentration": c_eq,
    }
    return metrics, (
        np.asarray(ts),
        np.asarray(traj.concentrations[:, :, 0]),
        t_fine,
        exact(t_fine),
    )


def heterogeneous_ring():
    n = 4
    network = CompartmentNetwork(
        motifs.memory_motif(),
        n,
        volumes=[1.0, 2.0, 0.5, 1.5],
        passive_edges=topology.ring(n),
        directed_edges=topology.chain(n, directed=True),
    )
    keys = jax.random.split(jax.random.PRNGKey(SEED), 4)
    params = NetworkParameters(
        rate_constants=10.0 ** jax.random.uniform(keys[0], (n, 6), minval=-1.0, maxval=1.0),
        passive_conductance=jax.random.uniform(keys[1], (n, 4), minval=0.05, maxval=1.0),
        directed_conductance=jax.random.uniform(keys[2], (n - 1, 4), minval=0.05, maxval=0.5),
    )
    c0 = jnp.zeros((n, 4)).at[0, 0].set(1.0).at[2, 0].set(0.5)
    ts = jnp.linspace(0.0, 20.0, 201)
    tight = simulate(network, params, c0, ts, TIGHT)
    coarse = simulate(network, params, c0, ts, SolverConfig("rk4", rk4_substeps=1))
    # Log-spaced output times for the figure (fast and slow time scales).
    ts_log = jnp.concatenate([jnp.zeros(1), jnp.geomspace(1e-3, 20.0, 300)])
    for_plot = simulate(network, params, c0, ts_log, TIGHT)
    metrics = {
        "tsit5_moiety_residual": float(conservation_residual(tight, jnp.ones(4))),
        "tsit5_num_steps": int(tight.num_steps),
        "tsit5_min_concentration_t_gt_0": float(jnp.min(tight.concentrations[1:])),
        "rk4_coarse_dt": 0.1,
        "rk4_coarse_moiety_residual": float(conservation_residual(coarse, jnp.ones(4))),
        "rk4_coarse_min_concentration_t_gt_0": float(jnp.min(coarse.concentrations[1:])),
        "rk4_coarse_max_abs_diff_vs_tsit5": float(
            jnp.max(jnp.abs(coarse.concentrations - tight.concentrations))
        ),
    }
    open_network = CompartmentNetwork(
        motifs.memory_motif(),
        2,
        volumes=[1.0, 2.5],
        passive_edges=topology.chain(2),
        throughflow=True,
    )
    open_params = NetworkParameters(
        rate_constants=jnp.array([2.0, 1.0, 0.2, 0.1, 3.0, 0.5]),
        passive_conductance=0.4,
        flow_rate=jnp.array([0.4, 0.0]),
        feed_concentration=jnp.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]),
    )
    open_traj = simulate(
        open_network,
        open_params,
        jnp.zeros((2, 4)),
        jnp.linspace(0.0, 10.0, 41),
        TIGHT,
        track_exchange=True,
    )
    metrics["open_species_balance_residual"] = float(
        species_balance_residual(open_traj, open_network)
    )
    metrics["figure_moiety_residual"] = float(conservation_residual(for_plot, jnp.ones(4)))
    return metrics, (np.asarray(ts_log[1:]), np.asarray(for_plot.concentrations[1:, 0, :]))


def gradient_checks():
    network = CompartmentNetwork(
        motifs.memory_motif(), 2, volumes=[1.0, 1.7], passive_edges=topology.chain(2)
    )
    c0 = jnp.array([[1.0, 0.0, 0.0, 0.0], [0.2, 0.1, 0.0, 0.3]])
    ts = jnp.linspace(0.0, 3.0, 4)
    target = jnp.full((3, 2, 4), 0.25)
    raw = {
        "k": inverse_positive(
            jnp.array([[2.0, 1.0, 0.2, 0.1, 3.0, 0.5], [1.5, 0.7, 0.3, 0.05, 1.0, 0.8]])
        ),
        "g": inverse_positive(jnp.array([[0.4, 0.2, 0.1, 0.3]])),
    }
    flat, unravel = ravel_pytree(raw)

    def loss(x, solver):
        p = unravel(x)
        params = NetworkParameters(positive(p["k"]), passive_conductance=positive(p["g"]))
        c = simulate(network, params, c0, ts, solver).concentrations[1:]
        return jnp.sum((c - target) ** 2)

    rk4 = SolverConfig("rk4", rk4_substeps=50)
    loss_rk4 = jax.jit(lambda x: loss(x, rk4))
    ad = np.asarray(jax.grad(loss_rk4)(flat))
    h = 1e-6
    fd = np.array(
        [
            (loss_rk4(flat.at[i].add(h)) - loss_rk4(flat.at[i].add(-h))) / (2 * h)
            for i in range(flat.size)
        ]
    )
    adaptive = np.asarray(jax.grad(lambda x: loss(x, TIGHT))(flat))
    fine = np.asarray(jax.grad(lambda x: loss(x, SolverConfig("rk4", rk4_substeps=400)))(flat))
    scale = np.maximum(np.abs(fd), 1e-12)
    metrics = {
        "n_parameters": int(flat.size),
        "fd_step": h,
        "rk4_ad_vs_fd_max_rel_error": float(np.max(np.abs(ad - fd) / scale)),
        "rk4_ad_vs_fd_max_abs_error": float(np.max(np.abs(ad - fd))),
        "tsit5_vs_rk4fine_max_abs_error": float(np.max(np.abs(adaptive - fine))),
        "tsit5_vs_rk4fine_max_rel_error": float(
            np.max(np.abs(adaptive - fine) / np.maximum(np.abs(fine), 1e-12))
        ),
    }
    return metrics, (ad, fd)


def style_axis(ax, title):
    ax.set_title(title, loc="left", fontsize=10, color=TEXT)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelsize=8)
    ax.xaxis.label.set_color(TEXT_2)
    ax.yaxis.label.set_color(TEXT_2)


def make_figure(conv, exchange_data, ring_data, grad_data, path, ring_residual, grad_rel):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), dpi=150)
    (ax_a, ax_b), (ax_c, ax_d) = axes

    h, err = np.array(conv["step_size"]), np.array(conv["abs_error"])
    ax_a.loglog(h, err, "o-", color=SERIES[0], lw=2, ms=6)
    ref = err[-1] * (h / h[-1]) ** 4
    ax_a.loglog(h, ref, "--", color=TEXT_2, lw=1)
    ax_a.annotate(
        "slope 4",
        (h[1], ref[1]),
        xytext=(6, -12),
        textcoords="offset points",
        fontsize=8,
        color=TEXT_2,
    )
    ax_a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax_a.set_xticks(h, [f"{value:g}" for value in h])
    ax_a.set_xlabel("RK4 step size h")
    ax_a.set_ylabel("|c_A(T) - exact|")
    style_axis(ax_a, "(a) RK4 convergence, A -> B")

    ts, num, t_fine, (e1, e2) = exchange_data
    labels = ("compartment 1 (V = 1)", "compartment 2 (V = 3)")
    for idx, (exact, label) in enumerate(zip((e1, e2), labels, strict=True)):
        ax_b.plot(t_fine, exact, color=SERIES[idx], lw=2)
        ax_b.plot(ts, num[:, idx], "o", color=SERIES[idx], ms=5, mfc="white", mew=1.5)
        anchor = np.searchsorted(t_fine, 1.0)
        ax_b.annotate(
            label,
            (t_fine[anchor], exact[anchor]),
            xytext=(8, 8 if idx == 0 else -14),
            textcoords="offset points",
            fontsize=8,
            color=TEXT,
        )
    ax_b.plot([], [], color=TEXT_2, lw=2, label="analytic")
    ax_b.plot([], [], "o", color=TEXT_2, ms=5, mfc="white", mew=1.5, label="Tsit5 (rtol 1e-10)")
    ax_b.set_xlabel("time")
    ax_b.set_ylabel("concentration of X")
    ax_b.legend(fontsize=8, frameon=False, loc="upper right")
    style_axis(ax_b, "(b) Passive exchange, unequal volumes")

    ts_ring, conc = ring_data
    names = motifs.memory_motif().species
    end_positions = np.log10(conc[-1])
    order = np.argsort(end_positions)
    placed = end_positions.copy()
    for prev, cur in itertools.pairwise(order):
        placed[cur] = max(placed[cur], placed[prev] + 0.3)
    for idx, name in enumerate(names):
        ax_c.loglog(ts_ring, conc[:, idx], color=SERIES[idx], lw=2, label=name)
        ax_c.annotate(
            name,
            (ts_ring[-1], 10 ** placed[idx]),
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=TEXT,
        )
    ax_c.set_xlim(ts_ring[0], ts_ring[-1] * 4)
    ax_c.set_xlabel("time (log scale)")
    ax_c.set_ylabel("concentration in compartment 0")
    ax_c.legend(fontsize=7, frameon=False, loc="lower right", ncol=2)
    ax_c.text(
        0.98,
        0.97,
        f"total-moiety drift {ring_residual:.1e}",
        transform=ax_c.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        color=TEXT_2,
    )
    style_axis(ax_c, "(c) Memory motif, compartment 0 of a 4-compartment ring")

    ad, fd = grad_data
    lim = np.max(np.abs(np.concatenate([ad, fd]))) * 1.1
    ax_d.plot([-lim, lim], [-lim, lim], "--", color=TEXT_2, lw=1)
    ax_d.plot(fd, ad, "o", color=SERIES[0], ms=6)
    ax_d.annotate(
        "y = x",
        (0.6 * lim, 0.6 * lim),
        xytext=(6, -10),
        textcoords="offset points",
        fontsize=8,
        color=TEXT_2,
    )
    ax_d.set_xlabel("central finite difference")
    ax_d.set_ylabel("autodiff (reverse mode)")
    ax_d.text(
        0.02,
        0.97,
        f"max relative error {grad_rel:.1e}",
        transform=ax_d.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        color=TEXT_2,
    )
    style_axis(ax_d, f"(d) Gradient check, {ad.size} raw parameters")

    fig.suptitle(
        "BIRN Phase 1 reference checks (float64, CPU)", x=0.01, ha="left", fontsize=12, color=TEXT
    )
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    metadata = run_metadata(REPO)
    metrics = {"first_order": first_order_errors(), "rk4_convergence": rk4_convergence()}
    metrics["bimolecular"], metrics["cstr"] = bimolecular_and_cstr()
    metrics["two_compartment"], exchange_data = two_compartment()
    metrics["ring_and_open"], ring_data = heterogeneous_ring()
    metrics["gradients"], grad_data = gradient_checks()
    figure = OUT / "phase1_reference_checks.png"
    make_figure(
        metrics["rk4_convergence"],
        exchange_data,
        ring_data,
        grad_data,
        figure,
        ring_residual=metrics["ring_and_open"]["figure_moiety_residual"],
        grad_rel=metrics["gradients"]["rk4_ad_vs_fd_max_rel_error"],
    )
    config = {
        "tight_solver": TIGHT.__dict__,
        "seed": SEED,
        "script": "examples/phase1_reference_checks.py",
    }
    write_manifest(OUT / "metrics.json", metrics=metrics)
    write_manifest(
        OUT / "manifest.json",
        metadata=metadata,
        config=config,
        outputs=["metrics.json", figure.name],
    )

    def show(section):
        for key, value in metrics[section].items():
            print(f"  {key}: {value}")

    for section in metrics:
        print(f"[{section}]")
        show(section)
    git = metadata["git"]
    print(f"Wrote {OUT.relative_to(REPO)} (git {git['sha'][:10]}, dirty={git['dirty']})")


if __name__ == "__main__":
    main()
