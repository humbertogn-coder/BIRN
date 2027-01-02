"""Reaction networks: species, reactant orders, product coefficients and invariants.

A reaction network with ``m`` species and ``R`` reactions is described by two nonnegative
integer matrices of shape ``(m, R)``:

* ``reactant_orders[s, l]`` — stoichiometric coefficient of species ``s`` on the reactant
  side of reaction ``l``. For elementary mass action this is also the kinetic order.
* ``product_coefficients[s, l]`` — coefficient of species ``s`` on the product side.

The net stoichiometric matrix is ``S = product_coefficients - reactant_orders``. Keeping the
two sides separate is essential for catalytic steps such as ``A + M -> P + M``: ``M`` has a
net coefficient of zero but still appears in the rate law.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.linalg import null_space

__all__ = [
    "ReactionNetwork",
    "conservation_laws",
    "is_conserved",
]


def _as_readonly_int_matrix(values: object, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2-D array of shape (n_species, n_reactions).")
    if array.size and not np.issubdtype(array.dtype, np.integer):
        if not np.all(np.isfinite(array)) or np.any(array != np.round(array)):
            raise ValueError(f"{name} must contain integers (fixed integer stoichiometry).")
    array = np.array(array, dtype=np.int64, copy=True)
    if np.any(array < 0):
        raise ValueError(f"{name} must be nonnegative.")
    array.setflags(write=False)
    return array


@dataclass(frozen=True, eq=False)
class ReactionNetwork:
    """Static description of a chemical reaction network.

    Parameters
    ----------
    species:
        Unique species names, length ``m``.
    reactant_orders:
        Integer array ``(m, R)`` of reactant-side coefficients (mass-action orders).
    product_coefficients:
        Integer array ``(m, R)`` of product-side coefficients.
    reaction_names:
        Optional names, length ``R``. Defaults to a human-readable equation per reaction.

    Notes
    -----
    Instances are immutable; arrays are stored read-only. A network with ``R = 0`` describes
    inert species (useful for transport-only systems). A reaction whose net stoichiometric
    column is zero (e.g. ``A + M -> A + M``) is rejected because it changes nothing.
    """

    species: tuple[str, ...]
    reactant_orders: np.ndarray
    product_coefficients: np.ndarray
    reaction_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        species = tuple(str(s) for s in self.species)
        if not species:
            raise ValueError("A reaction network needs at least one species.")
        if len(set(species)) != len(species):
            raise ValueError(f"Species names must be unique, got {species}.")
        reactants = _as_readonly_int_matrix(self.reactant_orders, "reactant_orders")
        products = _as_readonly_int_matrix(self.product_coefficients, "product_coefficients")
        if reactants.shape != products.shape:
            raise ValueError(
                "reactant_orders and product_coefficients must have the same shape, got "
                f"{reactants.shape} and {products.shape}."
            )
        if reactants.shape[0] != len(species):
            raise ValueError(
                f"Stoichiometry has {reactants.shape[0]} rows but {len(species)} species."
            )
        net = products - reactants
        null_columns = np.flatnonzero(~np.any(net != 0, axis=0))
        if null_columns.size:
            raise ValueError(f"Reactions {null_columns.tolist()} have no net effect.")
        object.__setattr__(self, "species", species)
        object.__setattr__(self, "reactant_orders", reactants)
        object.__setattr__(self, "product_coefficients", products)
        n_reactions = reactants.shape[1]
        names = tuple(str(n) for n in self.reaction_names)
        if not names:
            names = tuple(
                self._equation(l, species, reactants, products) for l in range(n_reactions)
            )
        if len(names) != n_reactions:
            raise ValueError(f"Expected {n_reactions} reaction names, got {len(names)}.")
        object.__setattr__(self, "reaction_names", names)

    # ------------------------------------------------------------------ constructors
    @classmethod
    def from_dicts(
        cls,
        species: Sequence[str],
        reactions: Sequence[tuple[Mapping[str, int], Mapping[str, int]]],
        reaction_names: Sequence[str] = (),
    ) -> ReactionNetwork:
        """Build a network from ``(reactants, products)`` coefficient dictionaries.

        Example: ``({"A": 1, "M": 1}, {"P": 1, "M": 1})`` encodes ``A + M -> P + M``.
        An empty dictionary denotes the empty complex (explicit source or sink).
        """
        species = tuple(species)
        index = {name: i for i, name in enumerate(species)}
        reactants = np.zeros((len(species), len(reactions)), dtype=np.int64)
        products = np.zeros_like(reactants)
        for l, (lhs, rhs) in enumerate(reactions):
            for side, target in ((lhs, reactants), (rhs, products)):
                for name, coefficient in side.items():
                    if name not in index:
                        raise ValueError(f"Unknown species {name!r} in reaction {l}.")
                    target[index[name], l] += coefficient
        return cls(species, reactants, products, tuple(reaction_names))

    @classmethod
    def inert(cls, species: Sequence[str]) -> ReactionNetwork:
        """Network without reactions (species are only transported, fed or withdrawn)."""
        species = tuple(species)
        empty = np.zeros((len(species), 0), dtype=np.int64)
        return cls(species, empty, empty)

    # ------------------------------------------------------------------ properties
    @property
    def n_species(self) -> int:
        return len(self.species)

    @property
    def n_reactions(self) -> int:
        return int(self.reactant_orders.shape[1])

    @property
    def stoichiometric_matrix(self) -> np.ndarray:
        """Net stoichiometric matrix ``S`` of shape ``(m, R)`` (products minus reactants)."""
        net = self.product_coefficients - self.reactant_orders
        net.setflags(write=False)
        return net

    def species_index(self, name: str) -> int:
        return self.species.index(name)

    def equations(self) -> tuple[str, ...]:
        """Human-readable equations, one per reaction."""
        return tuple(
            self._equation(l, self.species, self.reactant_orders, self.product_coefficients)
            for l in range(self.n_reactions)
        )

    @staticmethod
    def _equation(
        l: int, species: tuple[str, ...], reactants: np.ndarray, products: np.ndarray
    ) -> str:
        def side(column: np.ndarray) -> str:
            terms = [
                (f"{c} {species[s]}" if c != 1 else species[s])
                for s, c in enumerate(column)
                if c != 0
            ]
            return " + ".join(terms) if terms else "0"

        return f"{side(reactants[:, l])} -> {side(products[:, l])}"


def conservation_laws(stoichiometric_matrix: np.ndarray, rcond: float = 1e-10) -> np.ndarray:
    """Orthonormal basis of the left null space of ``S``.

    Returns an array ``W`` of shape ``(k, m)`` whose rows satisfy ``w @ S = 0``. For a closed
    system without exchange, every ``w`` defines a conserved linear combination of species
    amounts. The basis is numerical and orthonormal; it is not necessarily the nonnegative,
    chemically interpretable moiety basis.
    """
    s = np.asarray(stoichiometric_matrix, dtype=float)
    if s.ndim != 2:
        raise ValueError("stoichiometric_matrix must be 2-D (n_species, n_reactions).")
    if s.shape[1] == 0:
        return np.eye(s.shape[0])
    return null_space(s.T, rcond=rcond).T


def is_conserved(
    stoichiometric_matrix: np.ndarray, weights: np.ndarray, atol: float = 1e-12
) -> bool:
    """Whether the species weighting ``weights`` (length ``m``) satisfies ``w @ S = 0``."""
    s = np.asarray(stoichiometric_matrix, dtype=float)
    w = np.asarray(weights, dtype=float)
    return bool(np.allclose(w @ s, 0.0, rtol=0.0, atol=atol))
