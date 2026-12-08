import birn


def test_package_imports_and_has_version():
    assert isinstance(birn.__version__, str)
    assert birn.__version__
