"""BIRN lab: build, edit, run and compare small reactor graphs.

    from birn import lab

    spec = lab.example("two_tanks")
    run = lab.run(spec, inputs={"pulse": [1.0, 1.0, 0.0, 0.0]}, dt=1.0)
    print(run.summary())

Two modes are kept apart. A *signal* graph transforms features and claims no material
balance. A *physical* graph moves and converts amounts of matter. See ``docs/QUICKSTART.md``.
Importing this module does not change any JAX setting.
"""

from birn.lab.errors import DomainError, Issue, LabError, SpecError
from birn.lab.kinds import catalogue
from birn.lab.result import BatchResult, RunResult, run, run_batch
from birn.lab.spec import (
    Spec,
    ValidationReport,
    example,
    example_mapping,
    examples,
    from_dict,
    load,
    validate,
)

__all__ = [
    "BatchResult",
    "DomainError",
    "Issue",
    "LabError",
    "RunResult",
    "Spec",
    "SpecError",
    "ValidationReport",
    "catalogue",
    "example",
    "example_mapping",
    "examples",
    "from_dict",
    "load",
    "run",
    "run_batch",
    "validate",
]
