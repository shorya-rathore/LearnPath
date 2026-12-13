"""Smoke test confirming the project package can be imported."""


def test_learnpath_package_is_importable() -> None:
    import learnpath

    assert learnpath.__doc__

