"""Synthetic benchmark problems for BIRN-Hybrid (NumPy, noise-free targets).

Each problem has an in-distribution box (ID) and an out-of-distribution region (OOD) that
extends one variable beyond the training range (extrapolation). ``favourable`` marks
problems whose generating formula has the same algebraic form as a chemical activation or
interaction in the library (rational saturation, competitive binding); conclusions must not
rest on these alone.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import erfc

R = 8.314462618e-3  # kJ/mol/K
F_RT = 96485.33212 / 8.314462618


@dataclass(frozen=True)
class Problem:
    name: str
    group: int
    lows: tuple
    highs: tuple
    ood_var: int
    ood_range: tuple
    favourable: bool
    fn: callable
    description: str

    @property
    def d(self) -> int:
        return len(self.lows)

    def sample(self, n: int, rng, region: str = "id"):
        lo, hi = np.array(self.lows, float), np.array(self.highs, float)
        x = lo + (hi - lo) * rng.random((n, self.d))
        if region == "ood":
            a, b = self.ood_range
            x[:, self.ood_var] = a + (b - a) * rng.random(n)
        return x, self.fn(x)


def _xor(x):
    return (x[:, 0] * x[:, 1] > 0).astype(float)


def _friedman(x):
    return (
        10 * np.sin(np.pi * x[:, 0] * x[:, 1])
        + 20 * (x[:, 2] - 0.5) ** 2
        + 10 * x[:, 3]
        + 5 * x[:, 4]
    )


def _rational(x):
    return (1 + 2 * x[:, 0] - x[:, 1] ** 2) / (1 + x[:, 0] ** 2 + 0.5 * x[:, 1] ** 2)


def _exponential(x):
    return np.exp(0.7 * x[:, 0] - 0.5 * x[:, 1] ** 2)


def _interactions(x):
    return x[:, 0] * x[:, 1] + 2 * x[:, 2] * x[:, 3] * x[:, 4] + x[:, 5]


def _nonchemical(x):
    return np.sin(3 * x[:, 0]) + np.abs(x[:, 1]) - 0.5 * np.cos(2 * x[:, 0] * x[:, 1])


def _arrhenius(x):
    temp, ea = x[:, 0], x[:, 1]
    return np.exp(-ea / R * (1 / temp - 1 / 298.15))


def _langmuir(x):
    pa, pb, ka, kb = x.T
    return ka * pa / (1 + ka * pa + kb * pb)


def _mm_inhibition(x):
    s, inh, km = x.T
    return s / (km * (1 + inh / 1.0) + s)


def _diffusion(x):
    pos, t, temp = x.T
    d = 0.05 * np.exp(-30.0 / R * (1 / temp - 1 / 298.15))  # mm^2/h
    return erfc(pos / (2 * np.sqrt(d * t)))


def _coupled(x):
    k1, k2, t = 10 ** x[:, 0], 10 ** x[:, 1], x[:, 2]
    # B(t) for A -> B -> C, A0 = 1 (stable for k1 ~ k2)
    dk = k2 - k1
    small = np.abs(dk) < 1e-8
    frac = np.where(small, t, -np.expm1(-np.where(small, 1.0, dk) * t) / np.where(small, 1.0, dk))
    return k1 * np.exp(-k1 * t) * frac


def _degradation(x):
    n, temp, crate = x.T
    sei = 0.01 * np.sqrt(n / 100) * np.exp(-35.0 / R * (1 / temp - 1 / 298.15) / 2)
    plating = 2e-5 * n * crate**2 * np.exp(45.0 / R * (1 / temp - 1 / 298.15))
    return 1 - sei - plating


def _butler_volmer(x):
    eta, temp, log_i0, alpha = x.T
    f = F_RT / temp
    return 10**log_i0 * (np.exp(alpha * f * eta) - np.exp(-(1 - alpha) * f * eta))


PROBLEMS = {
    p.name: p
    for p in [
        Problem(
            "xor",
            1,
            (-1, -1),
            (1, 1),
            0,
            (1.0, 1.5),
            False,
            _xor,
            "XOR of signs (labels 0/1, squared loss)",
        ),
        Problem(
            "friedman",
            1,
            (0,) * 10,
            (0.8,) + (1,) * 9,
            0,
            (0.8, 1.0),
            False,
            _friedman,
            "Friedman #1 (10 inputs, 5 informative)",
        ),
        Problem(
            "rational",
            1,
            (-2, -2),
            (2, 2),
            0,
            (2.0, 3.0),
            True,
            _rational,
            "rational function of two variables",
        ),
        Problem(
            "exponential",
            1,
            (-2, -2),
            (2, 2),
            0,
            (2.0, 2.5),
            False,
            _exponential,
            "exp(0.7 x1 - 0.5 x2^2)",
        ),
        Problem(
            "interactions",
            1,
            (-1,) * 6,
            (1,) * 6,
            0,
            (1.0, 1.5),
            False,
            _interactions,
            "x1 x2 + 2 x3 x4 x5 + x6",
        ),
        Problem(
            "nonchemical",
            1,
            (-1.5, -1.5),
            (1.5, 1.5),
            0,
            (1.5, 2.25),
            False,
            _nonchemical,
            "sin(3 x1) + |x2| - 0.5 cos(2 x1 x2)",
        ),
        Problem(
            "arrhenius",
            2,
            (280, 20),
            (340, 60),
            0,
            (340, 370),
            False,
            _arrhenius,
            "k/k_ref = exp(-Ea/R (1/T - 1/298)), inputs T [K], Ea [kJ/mol]",
        ),
        Problem(
            "langmuir",
            2,
            (0, 0, 0.2, 0.2),
            (5, 5, 5, 5),
            0,
            (5, 10),
            True,
            _langmuir,
            "competitive Langmuir coverage of A",
        ),
        Problem(
            "mm_inhibition",
            2,
            (0, 0, 0.5),
            (10, 5, 5),
            0,
            (10, 20),
            True,
            _mm_inhibition,
            "Michaelis-Menten rate with competitive inhibitor (Ki = 1)",
        ),
        Problem(
            "diffusion",
            2,
            (0, 0.1, 280),
            (1, 2, 340),
            1,
            (2, 3),
            False,
            _diffusion,
            "erfc(x / 2 sqrt(D(T) t)), Arrhenius diffusivity",
        ),
        Problem(
            "coupled",
            2,
            (-1, -1, 0),
            (1, 1, 4),
            2,
            (4, 6),
            False,
            _coupled,
            "intermediate B(t) of A -> B -> C, inputs log10 k1, log10 k2, t",
        ),
        Problem(
            "degradation",
            2,
            (0, 283, 0.2),
            (500, 318, 1.5),
            0,
            (500, 800),
            False,
            _degradation,
            "capacity with SEI (sqrt) and plating (linear, cold, current^2) losses",
        ),
        Problem(
            "butler_volmer",
            2,
            (-0.1, 280, -1, 0.3),
            (0.1, 340, 1, 0.7),
            0,
            (0.1, 0.15),
            False,
            _butler_volmer,
            "Butler-Volmer current, inputs eta [V], T, log10 i0, alpha",
        ),
    ]
}
