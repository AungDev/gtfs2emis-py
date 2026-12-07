"""Version consistency between packaging metadata, docs and the package."""

from __future__ import annotations

import re
from pathlib import Path

try:  # tomllib is stdlib from Python 3.11; the dev extra pulls tomli on 3.10.
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - exercised by the 3.10 CI job
    import tomli as tomllib

import gtfs2emis_py

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"
SPHINX_CONF = Path(__file__).resolve().parents[1] / "docs" / "conf.py"
SPHINX_VERSION = re.compile(r'^version = "([^"]+)"$', re.MULTILINE)


def test_version_matches_pyproject() -> None:
    project = tomllib.loads(PYPROJECT.read_text())
    assert gtfs2emis_py.__version__ == project["project"]["version"]


def test_version_matches_sphinx_conf() -> None:
    match = SPHINX_VERSION.search(SPHINX_CONF.read_text())
    assert match is not None, "docs/conf.py has no version line"
    assert match.group(1) == gtfs2emis_py.__version__
