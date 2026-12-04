# Protein variant structural visualization

Start with [QUICKSTART.md](QUICKSTART.md), copy `configs/template.yaml` to a new project YAML, then open `protein_variant_visualization.ipynb` using the **Protein variants (.venv Python 3.12)** kernel. Set `CONFIG_FILE` in section 1 to your YAML file. The model section accepts any organism through `species`, `gene`, `uniprot`, and optional `display_name`; legacy `worm` configurations remain readable. The seven sections verify inputs, analyze each target site, record scientific approvals, generate figures and a preview, render the final movie on explicit request, and validate outputs.

`archive_manager.ipynb` is the separate, explicit archive workflow. Set its active-run path to the run directory from the main notebook, inspect its readiness and dry run, then enable copy-only archive creation. Four validated archives are under `archive/`, including the reproducible YAML PDHA1 archive and the preserved legacy PDHA1 archive.

## Project layout

- `src/`: reusable scientific algorithms, rendering, archival utilities, and notebook-facing workflow orchestration.
- `scripts/`: only reusable setup, notebook-build, fixture-build, download and validation helpers. Retired project scripts are outside the project in `historical_backups/`.
- `tests/fixtures/`: frozen regression inputs, copied into temporary test directories.
- `runs/`: independent YAML-configured project runs, including the reproducible PDHA1 run.
- `archive/`: immutable, checksum-verified completed projects.
- `maintenance/`: essential preservation ledgers only.
- `../historical_backups/`: sibling directory containing the pre-refactor backup, retired scripts/templates, the retired legacy active run, and historical maintenance records with checksums.

## Reproducibility

The notebook stores each run's configuration, retrieved source records, structures, alignments, fit matrices, figures, and movie outputs in its run directory. It refuses to initialize over a nonempty directory belonging to another run. Cached analysis is reused after a kernel restart. Scientific methods remain in `src/pipeline.py`, `src/multisite.py`, `src/structure_utils.py`, and related modules; the notebook only calls them through `src/workflow.py`.

To check the workspace from the project root:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The current workflow and optional-extension limits are documented in [QUICKSTART.md](QUICKSTART.md).
