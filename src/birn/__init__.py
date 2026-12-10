"""BIRN — Bio-Inspired Reactor Networks.

Differentiable compartmental chemical reaction networks (research prototype).
The public API below is the Phase 1 functional core; see ``docs/STATUS.md``.
"""

from birn import motifs, topology
from birn.kinetics import inverse_positive, mass_action_rates, positive
from birn.reactors import (
    AccountingState,
    CompartmentNetwork,
    NetworkParameters,
    Trajectory,
    batch_reactor,
    conservation_residual,
    cstr,
    make_vector_field,
    moiety_totals,
    simulate,
    species_balance_residual,
)
from birn.solvers import SolverConfig, solve
from birn.stoichiometry import ReactionNetwork, conservation_laws, is_conserved

__version__ = "0.0.1.dev0"

__all__ = [
    "AccountingState",
    "CompartmentNetwork",
    "NetworkParameters",
    "ReactionNetwork",
    "SolverConfig",
    "Trajectory",
    "__version__",
    "batch_reactor",
    "conservation_laws",
    "conservation_residual",
    "cstr",
    "inverse_positive",
    "is_conserved",
    "make_vector_field",
    "mass_action_rates",
    "moiety_totals",
    "motifs",
    "positive",
    "simulate",
    "solve",
    "species_balance_residual",
    "topology",
]
