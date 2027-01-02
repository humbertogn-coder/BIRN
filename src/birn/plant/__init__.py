"""BIRN-Plant: exact process-inspired primitives (Phase 1 of the plant extension).

Signal-mode memory operators with exact zero-order-hold transitions and the algebraic
bookkeeping units of a flowsheet. Specification: ``docs/BIRN_PLANT_RESEARCH_AND_IMPLEMENTATION.md``;
conventions and gates: ``docs/PLANT_PROTOCOL.md``; equations: ``docs/MATHEMATICS.md`` §11.

Time convention (shared with ``birn.network.SequenceReactorModel``): the input ``u[j]`` is
held constant over the interval ``[t_j, t_j + dt)`` and the feature at index ``j`` is the
state at the end of that interval, so feature ``j`` depends on ``u[0..j]`` only.
"""

from birn.plant.cascade import (
    cascade_matrices,
    cascade_rollout,
    cascade_transition,
    erlang_rtd,
    erlang_step_response,
    gamma_memory_rollout,
    tanks_in_series_rates,
)
from birn.plant.delay import delay_buffer_init, delay_buffer_push, delay_buffer_read, delay_line
from birn.plant.models import (
    PlantInfo,
    make_cascade,
    make_delay_bank,
    make_gamma_memory,
    make_hybrid,
    make_linear_plant,
    make_tank_bank,
    make_tapped_delay,
)
from birn.plant.reaction import (
    reaction_cstr_field,
    reaction_cstr_rollout,
    weak_reaction_rollout,
)
from birn.plant.units import (
    bounded_time_constant,
    cstr_bank,
    cstr_step,
    mix_signals,
    mix_streams,
    second_order_batch,
    separate_species,
    split_stream,
)

__all__ = [
    "PlantInfo",
    "bounded_time_constant",
    "cascade_matrices",
    "cascade_rollout",
    "cascade_transition",
    "cstr_bank",
    "cstr_step",
    "delay_buffer_init",
    "delay_buffer_push",
    "delay_buffer_read",
    "delay_line",
    "erlang_rtd",
    "erlang_step_response",
    "gamma_memory_rollout",
    "make_cascade",
    "make_delay_bank",
    "make_gamma_memory",
    "make_hybrid",
    "make_linear_plant",
    "make_tank_bank",
    "make_tapped_delay",
    "mix_signals",
    "mix_streams",
    "reaction_cstr_field",
    "reaction_cstr_rollout",
    "second_order_batch",
    "separate_species",
    "split_stream",
    "tanks_in_series_rates",
    "weak_reaction_rollout",
]
