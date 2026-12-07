"""Guard the tutorial notebooks: discovery, subdirectories and cell ids."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).parents[1]
NOTEBOOKS = ROOT / "notebooks"
BEGINNER = NOTEBOOKS / "basic_introduction"
FIGURES = BEGINNER / "figures"
EXECUTE = NOTEBOOKS / "execute.py"
IMAGE_REFERENCE = re.compile(r"!\[[^\]]*\]\((figures/[^)]+\.png)\)")


def _execute_module() -> ModuleType:
    """Load ``notebooks/execute.py`` without running its CLI entry point."""
    spec = importlib.util.spec_from_file_location("notebook_execute", EXECUTE)
    if spec is None or spec.loader is None:  # pragma: no cover - file exists in this repo
        raise ImportError(f"cannot load {EXECUTE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _notebook_paths() -> list[Path]:
    return sorted(
        path for path in NOTEBOOKS.rglob("*.ipynb") if ".ipynb_checkpoints" not in path.parts
    )


def test_discovery_covers_every_notebook_including_subdirectories() -> None:
    module = _execute_module()
    discovered = module.discover_notebooks()

    assert discovered == _notebook_paths()
    assert any(path.parent.name == "basic_introduction" for path in discovered)


def test_every_notebook_cell_has_a_stable_id() -> None:
    """nbformat assigns random ids to cells that lack one; a committed notebook must not."""
    missing: list[str] = []
    for path in _notebook_paths():
        notebook = json.loads(path.read_text())
        for index, cell in enumerate(notebook["cells"]):
            if "id" not in cell or not cell["id"]:
                missing.append(f"{path.relative_to(ROOT)}:cell {index}")

    assert not missing, f"notebook cells without an id: {missing}"


def _beginner_notebooks() -> list[Path]:
    return sorted(BEGINNER.glob("*.ipynb"))


def test_notebooks_resolve_data_from_the_notebook_location() -> None:
    """Working-directory paths break as soon as Jupyter opens the notebook elsewhere."""
    offenders: list[str] = []
    for path in _notebook_paths():
        notebook = json.loads(path.read_text())
        for index, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell["source"])
            if 'Path.cwd() / "tests' in source or 'Path.cwd() / "notebooks' in source:
                offenders.append(f"{path.relative_to(ROOT)}:cell {index}")

    assert not offenders, f"notebooks resolving data from the working directory: {offenders}"


def test_beginner_figure_references_resolve_without_orphans() -> None:
    referenced: set[Path] = set()
    for path in _beginner_notebooks():
        notebook = json.loads(path.read_text())
        references = [
            match
            for cell in notebook["cells"]
            if cell["cell_type"] == "markdown"
            for match in IMAGE_REFERENCE.findall("".join(cell["source"]))
        ]
        assert references, f"{path.name} has no figure references"
        for reference in references:
            image = path.parent / reference
            assert image.is_file(), f"{path.name} references missing {reference}"
            assert image.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", f"{reference} is not a PNG"
            assert image.stat().st_size > 5_000, f"{reference} is suspiciously small"
            referenced.add(image.resolve())

    on_disk = {image.resolve() for image in FIGURES.glob("*.png")}
    orphans = sorted(image.name for image in on_disk - referenced)
    assert not orphans, f"figures not referenced by any notebook: {orphans}"


def test_beginner_notebooks_store_no_figure_outputs() -> None:
    """Charts are PNG files; a stored plotly mime bundle would duplicate them."""
    offenders: list[str] = []
    for path in _beginner_notebooks():
        notebook = json.loads(path.read_text())
        for index, cell in enumerate(notebook["cells"]):
            for output in cell.get("outputs", []):
                if "application/vnd.plotly.v1+json" in output.get("data", {}):
                    offenders.append(f"{path.relative_to(ROOT)}:cell {index}")

    assert not offenders, f"beginner notebooks storing figure outputs: {offenders}"


def test_beginner_figure_markdown_follows_its_export_cell() -> None:
    """Each PNG preview must sit under the cell that writes it, with display commented out."""
    for path in _beginner_notebooks():
        notebook = json.loads(path.read_text())
        cells = notebook["cells"]
        references = 0
        for index, cell in enumerate(cells):
            if cell["cell_type"] != "markdown":
                continue
            for reference in IMAGE_REFERENCE.findall("".join(cell["source"])):
                references += 1
                assert index > 0, f"{path.name}: {reference} is the first cell"
                previous = cells[index - 1]
                assert previous["cell_type"] == "code", (
                    f"{path.name}: {reference} is not preceded by a code cell"
                )
                source = "".join(previous["source"])
                filename = reference.split("/", 1)[1]
                assert "figure.write_image" in source, (
                    f"{path.name}: the cell above {reference} does not export a PNG"
                )
                assert filename in source, f"{path.name}: the export cell does not write {filename}"
                assert source.rstrip().endswith(
                    "# display(figure) # run this for the interactive chart"
                ), f"{path.name}: the cell above {reference} does not end with the display comment"
        assert references, f"{path.name} has no figure previews"
