"""Reference reaction motifs used for verification and as default chemistry.

These are proposed defaults (master spec §4.2), not established optimal chemistry. Species
are dimensionless latent states unless a physical model is stated explicitly.
"""

from __future__ import annotations

from birn.stoichiometry import ReactionNetwork

__all__ = [
    "bimolecular",
    "first_order_decay",
    "memory_motif",
    "memory_motif_linear",
]


def first_order_decay() -> ReactionNetwork:
    """``A -> B`` (analytic reference: ``c_A = c_A0 exp(-k t)``)."""
    return ReactionNetwork.from_dicts(["A", "B"], [({"A": 1}, {"B": 1})])


def bimolecular() -> ReactionNetwork:
    """``A + B -> P``; conserved combinations ``A + P`` and ``B + P``."""
    return ReactionNetwork.from_dicts(["A", "B", "P"], [({"A": 1, "B": 1}, {"P": 1})])


_MEMORY_SPECIES = ("A", "M_fast", "M_slow", "P")


def memory_motif() -> ReactionNetwork:
    """Four-species nonlinear memory motif (master spec §4.2).

    Reactions, in order::

        0: A -> M_fast          1: M_fast -> A
        2: A -> M_slow          3: M_slow -> A
        4: A + M_fast -> P + M_fast   (catalytic, bilinear rate k4 * A * M_fast)
        5: P -> A

    Every reaction conserves ``A + M_fast + M_slow + P``. Reaction 4 is the only nonlinear
    term; ``M_fast`` acts as a catalyst (net coefficient zero, kinetic order one).
    """
    return ReactionNetwork.from_dicts(
        _MEMORY_SPECIES,
        [
            ({"A": 1}, {"M_fast": 1}),
            ({"M_fast": 1}, {"A": 1}),
            ({"A": 1}, {"M_slow": 1}),
            ({"M_slow": 1}, {"A": 1}),
            ({"A": 1, "M_fast": 1}, {"P": 1, "M_fast": 1}),
            ({"P": 1}, {"A": 1}),
        ],
    )


def memory_motif_linear() -> ReactionNetwork:
    """Linear-only ablation of :func:`memory_motif`.

    Identical except that reaction 4 is the first-order conversion ``A -> P``. Same species,
    same number of reactions and rate constants, same conserved total.
    """
    return ReactionNetwork.from_dicts(
        _MEMORY_SPECIES,
        [
            ({"A": 1}, {"M_fast": 1}),
            ({"M_fast": 1}, {"A": 1}),
            ({"A": 1}, {"M_slow": 1}),
            ({"M_slow": 1}, {"A": 1}),
            ({"A": 1}, {"P": 1}),
            ({"P": 1}, {"A": 1}),
        ],
    )
