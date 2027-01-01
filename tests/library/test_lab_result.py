"""Summaries, exports, batches, precision and legacy imports."""

import csv
import importlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import birn
from birn import lab


def test_export_is_complete_readable_and_protected(tmp_path):
    run = lab.run(lab.example("exchange_pair"), ts=[0.0, 1.0, 5.0])
    folder = run.export(tmp_path / "pair")
    files = {path.name for path in folder.iterdir()}
    assert files == {
        "config.json", "manifest.json", "summary.json", "outputs.csv", "states.npz",
        "architecture.mmd",
    }  # fmt: skip
    config = json.loads((folder / "config.json").read_text())
    assert lab.from_dict(config["spec"]) == run.spec
    assert config["run"]["solver"]["method"] == "tsit5" and config["run"]["ts"] == [0.0, 1.0, 5.0]
    with (folder / "outputs.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert float(rows[2]["A_pair[left.A]"]) == run.outputs["A_pair"][2, 0]  # exact round trip
    with np.load(folder / "states.npz", allow_pickle=False) as states:
        np.testing.assert_array_equal(states["state_amounts"], run.states["amounts"])
        assert json.loads(str(states["axes"]))["amounts"] == ["time", "node", "species"]
    with pytest.raises(FileExistsError, match="overwrite=True"):
        run.export(tmp_path / "pair")
    run.export(tmp_path / "pair", overwrite=True)


def test_manifest_has_provenance_and_no_private_information(tmp_path):
    data = {"pulse": [0.123456789, 1.0]}
    run = lab.run(lab.example("two_tanks"), inputs=data, dt=1.0)
    folder = run.export(tmp_path / "signal")
    manifest = json.loads((folder / "manifest.json").read_text())
    for key in ("birn_version", "git", "timestamp_utc", "platform", "precision", "versions", "cpu"):
        assert manifest[key]
    text = "".join((folder / n).read_text() for n in ("manifest.json", "config.json"))
    assert str(Path.home()) not in text and str(tmp_path) not in text
    assert "0.123456789" not in text  # the input appears only as a hash
    again = lab.run(lab.example("two_tanks"), inputs=data, dt=1.0)
    assert again.manifest["run_sha256"] == manifest["run_sha256"]
    other = lab.run(lab.example("two_tanks"), inputs={"pulse": [0.5, 1.0]}, dt=1.0)
    assert other.manifest["run_sha256"] != manifest["run_sha256"]


def test_null_diagnostics_are_explained(tmp_path):
    for name, explained in (("reacting_cstr", True), ("exchange_pair", False)):
        folder = lab.run(lab.example(name), ts=[0.0, 1.0]).export(tmp_path / name)
        summary = json.loads((folder / "summary.json").read_text())
        assert (summary["diagnostics"]["invariant_drift"] is None) is explained
        assert (summary["explanation_of_null"] is not None) is explained


def test_batch_counts_every_attempt():
    cases = {
        "pair": lab.example("exchange_pair"),
        "negative": lab.example_mapping("invalid_negative_volume"),
        "cstr": lab.example_mapping("reacting_cstr"),
    }
    batch = lab.run_batch(cases, ts=[0.0, 1.0])
    assert "3 attempted, 2 successful, 0 failed, 1 invalid" in batch.summary()
    assert [row["status"] for row in batch.rows] == ["ok", "invalid", "ok"]
    assert set(batch.results) == {"pair", "cstr"}
    assert "nodes.left.volume" in batch.rows[1]["message"]
    solver = birn.SolverConfig(max_steps=1)
    assert (
        lab.run_batch({"pair": cases["pair"]}, ts=[0, 9], solver=solver).rows[0]["code"] == "solver"
    )


def test_import_leaves_precision_alone_and_float32_is_announced():
    """Runs in a fresh process because the tests switch float64 on."""
    code = (
        "import jax; from birn import lab; assert not jax.config.read('jax_enable_x64');"
        "r = lab.run(lab.example('exchange_pair'), ts=[0., 1., 5.]);"
        "assert r.status == 'ok', r.summary();"
        "assert abs(r.outputs['A_pair'][-1, 0] - 0.366525) < 1e-4;"
        "s = lab.run(lab.example('two_tanks'), inputs={'pulse': [1., 1., 0., 0.]}, dt=1.);"
        "assert abs(s.outputs['memory'][-1, 1] - 0.2386512) < 1e-6;"
        "assert 'float32' in s.summary() and 'jax_enable_x64' in s.summary()"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_quick_start_import_stays_light():
    """Research modules, scikit-learn and plotting are not loaded by the library layer."""
    code = (
        "import sys; from birn import lab;"
        "heavy = ('matplotlib', 'sklearn', 'pybamm', 'pandas');"
        "research = ('aging', 'criticism', 'interrogation', 'forecast', 'hybrid', 'physarum',"
        " 'recovery', 'electrochem');"
        "loaded = [m for m in sys.modules if m.split('.')[0] in heavy"
        " or any(m.startswith('birn.' + r) for r in research)];"
        "assert not loaded, loaded"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


LEGACY = json.loads((Path(__file__).parent / "legacy_api.json").read_text())


@pytest.mark.parametrize("module", sorted(LEGACY))
def test_public_names_of_the_base_revision_still_exist(module):
    """Names exported at the base revision 1bdb9be (docs/INTEGRATION_MAP.md)."""
    loaded = importlib.import_module(module)
    missing = [name for name in LEGACY[module] if not hasattr(loaded, name)]
    assert not missing
