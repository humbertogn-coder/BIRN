"""Training and inference cost of each model (H6), measured on an otherwise idle machine.

    python benchmarks/hybrid/cost.py CONFIG [--single-thread]

Width 32, 4 inputs, float32. Training: one Adam step on a batch of 64 (the step used by
the benchmark), median over 15 repetitions of 200 jitted steps. Inference: forward pass on
2000 samples, median over 30 repetitions. Memory: XLA temporary buffer size of the compiled
training step (``memory_analysis``). Output: ``artifacts/hybrid/<experiment>/cost.json``.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

if "--single-thread" in sys.argv:
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"

import jax
import jax.numpy as jnp
import numpy as np
import optax

from birn.hybrid import models as M

ROOT = Path(__file__).resolve().parents[2]
WIDTH, D_IN, BATCH, N_INFER = 32, 4, 64, 2000


def measure(name):
    init, apply, _ = M.build(name, D_IN, WIDTH)
    params = init(jax.random.PRNGKey(0))
    tx = optax.chain(optax.clip_by_global_norm(10.0), optax.scale_by_adam())
    state = tx.init(params)
    x = jax.random.normal(jax.random.PRNGKey(1), (BATCH, D_IN))
    y = jax.random.normal(jax.random.PRNGKey(2), (BATCH,))
    xi = jax.random.normal(jax.random.PRNGKey(3), (N_INFER, D_IN))

    def step(carry, _):
        p, s = carry
        g = jax.grad(lambda p: jnp.mean((apply(p, x) - y) ** 2))(p)
        u, s = tx.update(g, s, p)
        return (jax.tree_util.tree_map(lambda a, b: a - 1e-3 * b, p, u), s), None

    train = jax.jit(lambda c: jax.lax.scan(step, c, None, length=200)[0])
    one_step = jax.jit(lambda c: step(c, None)[0])
    infer = jax.jit(apply)
    compiled = one_step.lower((params, state)).compile()
    mem = compiled.memory_analysis()
    temp = int(getattr(mem, "temp_size_in_bytes", -1)) if mem is not None else -1
    jax.block_until_ready(train((params, state)))
    jax.block_until_ready(infer(params, xi))
    t_train = []
    for _ in range(15):
        t0 = time.perf_counter()
        jax.block_until_ready(train((params, state)))
        t_train.append((time.perf_counter() - t0) / 200)
    t_inf = []
    for _ in range(30):
        t0 = time.perf_counter()
        jax.block_until_ready(infer(params, xi))
        t_inf.append(time.perf_counter() - t0)
    return {
        "n_params": M.count_params(params),
        "train_step_us": 1e6 * float(np.median(t_train)),
        "inference_ms": 1e3 * float(np.median(t_inf)),
        "train_temp_bytes": temp,
    }


def main(argv=None):
    argv = [a for a in (sys.argv[1:] if argv is None else argv) if not a.startswith("--")]
    cfg = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    out = {name: measure(name) for name in M.ALL_MODELS}
    path = ROOT / "artifacts" / "hybrid" / cfg["experiment"] / "cost.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for k, v in out.items():
        print(
            f"{k:15s} P={v['n_params']:5d} train {v['train_step_us']:8.1f} us/step "
            f"infer {v['inference_ms']:6.3f} ms temp {v['train_temp_bytes']}"
        )


if __name__ == "__main__":
    main()
