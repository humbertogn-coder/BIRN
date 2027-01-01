"""Small deterministic data sets with known answers."""

from __future__ import annotations

import math

import numpy as np

from birn.lab.errors import LabError
from birn.lab.learn import Dataset, Split
from birn.lab.result import arrays_digest
from birn.lab.validate import suggestion

__all__ = ["dataset"]


def dataset(name: str, *, seed: int = 17) -> Dataset:
    """Generate a bundled data set. Available: ``"pulse_memory"``."""
    builders = {"pulse_memory": _pulse_memory}
    if name not in builders:
        raise LabError(f"no data set named {name!r}. {suggestion(name, builders)}")
    return builders[name](seed)


def _pulse_memory(seed: int) -> Dataset:
    """Protocol ``library-pulse-v1`` (``configs/library/library_pulse_v1.json``).

    32 episodes of 96 unit intervals; each input level is held for four intervals. Targets:
    ``delayed[j] = u[j-3]`` and ``mixed[j] = 0.7 z1[j] + 0.3 z2[j]``, where ``z1`` and ``z2`` are
    the end-of-interval states of two tanks with rates 1 and 0.25. The targets come from the
    scalar recurrence below, not from the library. Scores use samples 3 and later.
    """
    levels = np.random.Generator(np.random.PCG64(seed)).uniform(0.0, 1.0, size=(32, 24))
    pulses = np.repeat(levels, 4, axis=1)
    targets = np.zeros((32, 96, 2))
    keep_fast, keep_slow = math.exp(-1.0), math.exp(-0.25)
    for episode, sequence in enumerate(pulses):
        fast = slow = 0.0
        for j, u in enumerate(sequence):
            fast = keep_fast * fast + (1.0 - keep_fast) * u
            slow = keep_slow * slow + (1.0 - keep_slow) * u
            targets[episode, j] = (sequence[j - 3] if j >= 3 else 0.0, 0.7 * fast + 0.3 * slow)
    mask = np.ones((96, 2), bool)
    mask[:3] = False

    def split(first: int, stop: int) -> Split:
        return Split.from_arrays(
            [{"pulse": pulses[i]} for i in range(first, stop)],
            list(targets[first:stop]),
            target_names=("delayed", "mixed"),
            dt=1.0,
            ids=[str(i) for i in range(first, stop)],
            masks=[mask] * (stop - first),
        )

    metadata = {
        "protocol": "library-pulse-v1",
        "generator": "numpy Generator(PCG64(seed)).uniform(0, 1, size=(32, 24)), levels held x4",
        "seed": seed,
        "input_sha256": arrays_digest({"pulse": pulses}),
        "scored_from_index": 3,
        "purpose": "teaching fixture with a known answer; not for ranking architectures",
    }
    return Dataset("pulse_memory", split(0, 20), split(20, 26), split(26, 32), metadata)
