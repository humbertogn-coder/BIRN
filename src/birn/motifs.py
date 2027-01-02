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
    "random_conversion_network",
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


def random_conversion_network(
    n_species: int, n_conversions: int, n_catalytic: int, seed: int, prefix: str = "X"
) -> ReactionNetwork:
    """Unstructured mass-conserving network used as a monolithic (single-compartment) control.

    Species ``X0 .. X{n-1}``. Reactions:

    * a conversion ring ``X_i -> X_{i+1 mod n}`` (``n`` reactions) so that every species is
      produced and consumed;
    * ``n_conversions - n`` further first-order conversions ``X_i -> X_j`` drawn uniformly
      without replacement from the remaining ordered pairs;
    * ``n_catalytic`` bimolecular catalytic conversions ``X_i + X_c -> X_j + X_c`` with
      distinct ``i, j, c``, drawn without replacement.

    Every reaction conserves the total amount. Deterministic for a given ``seed``.
    """
    if n_species < 3:
        raise ValueError("n_species must be >= 3 (catalytic steps need three species).")
    if n_conversions < n_species:
        raise ValueError("n_conversions must be >= n_species (the ring uses n_species).")
    import numpy as np  # local: keep the module light

    rng = np.random.default_rng(seed)
    ring = [(i, (i + 1) % n_species) for i in range(n_species)]
    others = [
        (i, j) for i in range(n_species) for j in range(n_species) if i != j and (i, j) not in ring
    ]
    extra = n_conversions - n_species
    if extra > len(others):
        raise ValueError("Too many conversions requested.")
    chosen = [others[k] for k in rng.choice(len(others), size=extra, replace=False)]
    triples = [
        (i, j, c)
        for i in range(n_species)
        for j in range(n_species)
        for c in range(n_species)
        if len({i, j, c}) == 3
    ]
    if n_catalytic > len(triples):
        raise ValueError("Too many catalytic reactions requested.")
    catalytic = [triples[k] for k in rng.choice(len(triples), size=n_catalytic, replace=False)]
    name = [f"{prefix}{i}" for i in range(n_species)]
    reactions = [({name[i]: 1}, {name[j]: 1}) for i, j in ring + chosen]
    reactions += [({name[i]: 1, name[c]: 1}, {name[j]: 1, name[c]: 1}) for i, j, c in catalytic]
    return ReactionNetwork.from_dicts(name, reactions)
