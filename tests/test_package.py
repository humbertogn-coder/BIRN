import birn


def test_package_imports_and_has_version():
    assert isinstance(birn.__version__, str)
    assert birn.__version__


def test_version_is_the_same_everywhere():
    """The installed metadata, the module and (in a checkout) pyproject.toml must agree."""
    import tomllib
    from importlib import metadata
    from pathlib import Path

    assert metadata.version("birn") == birn.__version__
    project = Path(__file__).resolve().parents[1] / "pyproject.toml"
    if project.exists():
        assert tomllib.loads(project.read_text("utf-8"))["project"]["version"] == birn.__version__
