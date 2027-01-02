"""The documentation is executed: code blocks run, printed output matches, links exist."""

import json
import re
from pathlib import Path

import pytest

from birn import lab

ROOT = Path(__file__).resolve().parents[2]
PAGES = ["README.md", "CONTRIBUTING.md", "CHANGELOG.md"] + [
    f"docs/{name}.md"
    for name in (
        "QUICKSTART", "CONCEPTS", "ARCHITECTURES", "API", "LIMITATIONS", "TROUBLESHOOTING",
        "EXTENDING", "VALIDATION", "EVIDENCE",
    )
]  # fmt: skip


def blocks(page, language):
    text = (ROOT / page).read_text(encoding="utf-8")
    return re.findall(rf"^```{language}\n(.*?)^```", text, flags=re.M | re.S)


@pytest.mark.parametrize("page", ["README.md", "docs/QUICKSTART.md"])
def test_python_blocks_run_in_order(page, capsys):
    namespace = {}
    code = blocks(page, "python")
    assert code
    for block in code:
        exec(compile(block, page, "exec"), namespace)
    printed = capsys.readouterr().out
    for expected in blocks(page, "text"):
        assert expected.strip() in printed


def test_json_blocks_are_valid_graphs():
    *graphs, entries = [json.loads(block) for block in blocks("docs/ARCHITECTURES.md", "json")]
    assert len(graphs) == 2
    for mapping in graphs:
        lab.from_dict(mapping)
    mapping = lab.example_mapping("two_tanks")
    mapping["nodes"]["line"] = {"kind": "cascade", "params": {"stages": 2, "tau": 1.0}}
    mapping["edges"].append({"from": "input.pulse", "to": "line.in"})
    assert len(lab.from_dict(mapping | {"trainable": entries}).resolved()["trainable"]) == 2


def test_api_page_covers_every_public_name():
    text = (ROOT / "docs/API.md").read_text(encoding="utf-8")
    missing = [name for name in lab.__all__ if not re.search(rf"\b{name}\b", text)]
    assert not missing


@pytest.mark.skipif(
    not (ROOT / "docs" / "EVIDENCE.md").exists(),
    reason="the source archive leaves out the research documents that some pages link to",
)
@pytest.mark.parametrize("page", PAGES)
def test_relative_links_exist(page):
    source = ROOT / page
    for target in re.findall(r"\]\((?!https?:|#)([^)#]+)", source.read_text(encoding="utf-8")):
        assert (source.parent / target).exists(), f"{page} -> {target}"
