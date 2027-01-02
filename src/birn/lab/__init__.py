"""BIRN lab: build, edit, run and compare small reactor graphs.

    from birn import lab

    spec = lab.example("two_tanks")
    run = lab.run(spec, inputs={"pulse": [1.0, 1.0, 0.0, 0.0]}, dt=1.0)
    print(run.summary())

Two modes are kept apart. A *signal* graph transforms features and claims no material
balance. A *physical* graph moves and converts amounts of matter. See ``docs/QUICKSTART.md``.
Importing this module does not change any JAX setting.
"""

from birn.lab.data import dataset
from birn.lab.errors import DomainError, Issue, LabError, SpecError
from birn.lab.estimate import Training
from birn.lab.kinds import catalogue
from birn.lab.learn import (
    Case,
    Comparison,
    Dataset,
    Episode,
    Evaluation,
    FittedModel,
    Split,
    compare,
    evaluate,
    fit,
    load_model,
)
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
    "Case",
    "Comparison",
    "Dataset",
    "DomainError",
    "Episode",
    "Evaluation",
    "FittedModel",
    "Issue",
    "LabError",
    "RunResult",
    "Spec",
    "SpecError",
    "Split",
    "Training",
    "ValidationReport",
    "catalogue",
    "compare",
    "dataset",
    "evaluate",
    "example",
    "example_mapping",
    "examples",
    "fit",
    "from_dict",
    "load",
    "load_model",
    "run",
    "run_batch",
    "validate",
]
