"""Frozen BIRN-Plant configurations and the pre-registered decision rule."""

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "benchmarks" / "plant"))
import run as plant_run  # noqa: E402

PHASE2 = json.loads((REPO / "configs" / "plant" / "phase2_memory.json").read_text())
PHASE3 = json.loads((REPO / "configs" / "plant" / "phase3_hybrid.json").read_text())


def test_configurations_expand_to_the_declared_models():
    models = plant_run.expand_models(PHASE2)
    assert len(models) == 15 * 4 and "gru_k32" in models and models["bank_learned_k8"]["k"] == 8
    assert set(PHASE3["decision_rule"]["controls"]) < set(PHASE3["models"])
    assert PHASE3["decision_rule"]["candidate"] == "plant_hybrid"
    assert PHASE3["lr_selection_seed"] not in PHASE3["seeds"] and len(PHASE3["seeds"]) == 5


def test_data_seeds_are_new_and_disjoint_from_calibration_and_legacy_seeds():
    legacy = {301, 302, 303, 401, 402, 403}
    seen = set()
    for config in (PHASE2, PHASE3):
        for task in config["data"]["tasks"].values():
            seeds, calibration = (
                set(task["seeds"].values()),
                set(task["calibration_seeds"].values()),
            )
            assert len(seeds) == 3 and not seeds & calibration and not seeds & legacy
            seen |= seeds
    assert seen == {1301, 1302, 1303, 1401, 1402, 1403, 1501, 1502, 1503}


@pytest.mark.parametrize("name", ["plant_weak", "plant_product", "plant_linear", "delay_mlp"])
def test_phase3_models_have_32_features(name):
    model = plant_run.build(PHASE3["models"][name], 0, PHASE3)
    assert model["n_features"] == 32 and model["trainable"]


def entry(values, seconds, seeds=(10, 11, 12, 13, 14)):
    return {
        "mean": sum(values) / len(values),
        "values": list(values),
        "seeds": list(seeds)[: len(values)],
        "train_wall_s": seconds,
    }


def decision(candidate, control, deterministic=None):
    table = {"plant_hybrid": candidate, "gru16": control}
    if deterministic is not None:
        table["lag_product11"] = deterministic
    return plant_run.decide({"task": table}, PHASE3)["task"]


def test_decision_rule_accuracy_branch():
    win = decision(entry([0.08] * 5, 100.0), entry([0.10] * 5, 5.0))
    assert win["supported_by_accuracy"] and win["supported"] and win["strongest_control"] == "gru16"
    # 10 % better on average but worse in one seed: not supported.
    mixed = decision(
        entry([0.05, 0.05, 0.05, 0.05, 0.25], 100.0), entry([0.10, 0.1, 0.1, 0.1, 0.2], 5.0)
    )
    assert mixed["seeds_where_candidate_is_better"] == 4 and not mixed["supported"]
    # Only 5 % better: not supported by accuracy; slower, so not by cost either.
    small = decision(entry([0.095] * 5, 100.0), entry([0.10] * 5, 5.0))
    assert not small["supported"]


def test_decision_rule_cost_branch_and_strongest_control():
    cheap = decision(entry([0.105] * 5, 2.0), entry([0.10] * 5, 5.0))
    assert cheap["supported_by_cost"] and cheap["supported"] and not cheap["supported_by_accuracy"]
    # A deterministic control with a lower error becomes the strongest control.
    oracle = decision(
        entry([0.08] * 5, 2.0), entry([0.10] * 5, 5.0), entry([1e-6], 0.0, seeds=(None,))
    )
    assert oracle["strongest_control"] == "lag_product11" and not oracle["supported"]
