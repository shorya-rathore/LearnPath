"""Smoke test confirming the project package can be imported."""

from importlib.resources import files
from pathlib import Path


def test_learnpath_package_is_importable() -> None:
    import learnpath

    assert learnpath.__doc__


def test_packaged_demo_resources_match_project_sources() -> None:
    resources = files("learnpath").joinpath("resources")
    root = Path(__file__).resolve().parents[1]

    assert resources.joinpath("physics_graph.json").read_bytes() == (
        root / "simulator" / "physics_graph.json"
    ).read_bytes()
    assert resources.joinpath("index.html").read_bytes() == (
        root / "static" / "index.html"
    ).read_bytes()

