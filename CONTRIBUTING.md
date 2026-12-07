# Contributing

Development setup for gtfs2emis-py. Commands run from the package root — the
repository root in the released tree, `gtfs2emis-py/` in the development
checkout. To install the released package instead, see the [README](README.md).

## Development environment (uv)

The environment is managed with [uv](https://docs.astral.sh/uv/) and pinned by
`uv.lock`; CI installs with `--locked`, so a stale lockfile is a build failure
rather than a local-only difference.

```bash
uv sync --locked --extra dev
```

`pandas` is capped below 3 in `pyproject.toml` while `gtfs-kit` 13.0.1 declares
`fare_attributes.transfer_duration` as `Int16`; pandas 3 refuses the cast the
Detroit feed needs, so `read_feed()` fails there. The reason and the removal
condition are recorded in [`docs/core_dependencies.md`](docs/core_dependencies.md),
together with the conda-forge fallback for platforms that have no PyPI wheels.

Run the same gates CI runs:

```bash
uv run pytest --cov            # coverage floor is 90 % ([tool.coverage.report])
uv run ruff check .
uv run ruff format --check .
uv run mypy src
```

## Development environment (conda)

Conda supplies the interpreter; pip still installs the package into it. The
commands are identical under Anaconda, Miniconda and micromamba, and 3.12 is
the version the CI and release workflows run.

```bash
conda create -n gtfs2emis-py -c conda-forge python=3.12
conda activate gtfs2emis-py
python -m pip install -e ".[dev]"
```

Two rules for this route:

- **`uv sync` is for the non-conda workflow.** It creates its own `.venv` and
  ignores the activated conda interpreter, so the package lands where `python`
  does not look. To use uv as the installer inside the env, name the
  interpreter: `uv pip install --python "$CONDA_PREFIX/bin/python" -e ".[dev]"`.
- **Do not `conda install pandas` afterwards.** conda-forge resolves pandas
  3.x today, which is outside the cap described above. Where no PyPI wheel
  exists for the platform, or the stack must link one specific GDAL, use the
  conda-forge recipe in [`docs/core_dependencies.md`](docs/core_dependencies.md).

Verify the install:

```bash
python -c "import gtfs2emis_py, pandas; print(gtfs2emis_py.__version__, pandas.__version__)"
```

The pandas field must start with `2.`; a `3.x` there means a conda step
overrode the cap. `pip` resolves the ranges in `pyproject.toml`, not `uv.lock`,
so a conda environment is floating — `uv sync --locked` is the route whose
versions the parity fixtures were produced with.

## Running the tutorials

`notebooks/` is an executable tour of the public surface. Execute every
notebook in memory (discovery is recursive, committed outputs are not
rewritten) with:

```bash
uv sync --locked --extra dev --extra notebooks
uv run python notebooks/execute.py
```

`execute.py --fetch` also runs the notebooks that read a fetch-only CETESB,
EMFAC or MOVES table; it needs the `data` extra and network access on the first
run. Release CI runs that path so those tutorials are covered rather than
skipped.
