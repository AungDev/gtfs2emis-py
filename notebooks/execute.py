"""Execute every tutorial notebook.

Run from `gtfs2emis-py/`:
    uv run python notebooks/execute.py
    uv run python notebooks/execute.py --fetch

Notebooks in subdirectories (the beginner set under `basic_introduction/`) are
discovered and executed too, so a tutorial cannot rot because CI only looked at
the top level. Each notebook runs with its own directory as the working
directory, matching Jupyter; tutorials resolve the package root by walking up
from there rather than assuming the runner's cwd.

CI uses this script; it executes in memory and does not rewrite the committed
notebooks, so a failure is a real execution failure rather than a git diff.

By default, notebooks that read an EF table which is not redistributable
(CETESB, EMFAC, MOVES) are skipped when that table is absent. Pass ``--fetch``
to execute them too; each affected notebook pre-warms the verified cache with
``load_ef_table(..., fetch=True)``, which needs the ``data`` extra and network
access on the first run. Release CI runs this network path so the tutorials are
covered rather than silently skipped.
"""

from __future__ import annotations

import argparse
import sys
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # the notebooks extra, absent from the lint and test jobs
    from nbformat import NotebookNode

HERE = Path(__file__).resolve().parent
TABLES = ("brazil_cetesb", "usa_emfac", "usa_moves", "europe_emep")


def packaged(table: str) -> bool:
    """Return True when ``data/ef/<table>.parquet`` ships with this tree."""
    data = resources.files("gtfs2emis_py").joinpath("data", "ef")
    return data.joinpath(f"{table}.parquet").is_file()


def required_tables(notebook: NotebookNode) -> list[str]:
    """EF tables named by the notebook's code cells."""
    code = "\n".join(
        "".join(cell.get("source", "")) for cell in notebook.cells if cell.cell_type == "code"
    )
    return [table for table in TABLES if table in code]


def discover_notebooks() -> list[Path]:
    """Every tutorial notebook under ``notebooks/``, subdirectories included.

    Sorted by path so the top-level numbered tour runs first and the beginner
    set follows; editor checkpoint directories are skipped.
    """
    return sorted(path for path in HERE.rglob("*.ipynb") if ".ipynb_checkpoints" not in path.parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fetch",
        action="store_true",
        help=(
            "execute tutorials that need unpackaged EF tables (requires the data extra and network)"
        ),
    )
    args = parser.parse_args(argv)
    # Imported here so discovery stays importable without the notebooks extra;
    # the lint and test jobs install only `dev`, while execution needs nbformat
    # and nbclient at run time.
    import nbformat
    from nbclient import NotebookClient

    notebooks = discover_notebooks()
    if not notebooks:
        print("no notebooks found", file=sys.stderr)
        return 1
    executed = skipped = 0
    for path in notebooks:
        name = path.relative_to(HERE).as_posix()
        notebook = nbformat.read(path, as_version=4)
        missing = [table for table in required_tables(notebook) if not packaged(table)]
        if missing and not args.fetch:
            print(f"skipped {name}: requires {', '.join(missing)}")
            skipped += 1
            continue
        client = NotebookClient(
            notebook,
            timeout=600,
            kernel_name="python3",
            resources={"metadata": {"path": str(path.parent)}},
        )
        client.execute()
        print(f"executed {name}")
        executed += 1
    print(f"{executed} executed, {skipped} skipped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
