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
# Current scientific engine

Scientific methodology 3.0 uses the same analysis engine for new legacy JSON and
YAML configurations. It reports positional evidence separately from local fitting
validity, conservation and biological modeling suitability. Local fits use sequence,
TM-align and consensus correspondences with identical safeguards and fixed target
assignments. Explicit positional approval allows global views; local/domain views
require separate transform approval. See QUICKSTART.md for selection syntax and
version-aware resume behavior. Completed historical runs and archives retain their
original results and frozen implementation.

Notebook reporting uses shared compact evidence tables (`src/scientific_reporting.py`)
for positional, sequence, global/domain/local structural, conservation and biological
suitability evidence. Full diagnostics remain in JSON; Markdown reports contain
readable tables. Section 4 separates review from explicit approvals, and Section 5
lists valid visualization identifiers before selection. Audience labels describe
the selected method in plain language. These presentation changes retain scientific
methodology 3.0.0 and its numerical behavior.

For sequential multisite previews, `ALIGNMENT='approved_local'` starts from the
global comparison and visits each selected site's separately approved local fit.
Section 4b must record an exact `local:SOURCE:WINDOW` approval for every selected
site. The visualization record freezes each fit identifier and transform checksum;
single-site and simultaneous options retain their existing behavior.

Section 5b also provides an optional interactive viewer. It consumes the saved
structures, correspondence records, approvals, and transform matrices without
rerunning analysis or generating a movie. Set `LAUNCH_INTERACTIVE_VIEWER=True`
in the notebook viewer cell, choose `VIEWER_SITES`, `VIEWER_ALIGNMENT`, and
`VIEWER_BACKEND`, then use the returned `interactive_viewer` object for site,
alignment, visibility, opacity, label, full/close-up, reset-camera, and PNG
screenshot controls. `approved_local` keeps a separate saved rigid transform per
site; it never combines independent local fits into one superposition.
The notebook displays an ipywidgets panel beside the viewer with visibility,
opacity, site, permitted-alignment, labels, view, camera-reset, and screenshot
controls. A single site may use its approved local fit interactively; movie mode
restrictions remain unchanged.

The base environment includes PyVista. For embedded VS Code/Jupyter rendering,
install its optional Trame extras in the project environment:

```bash
python -m pip install "pyvista[jupyter]"
```

If the embedded backend is unavailable, set `VIEWER_BACKEND='native'` to open a
regular PyVista window. Close the viewer with `interactive_viewer.close()` when
finished. The viewer is exploratory and does not change scientific approvals or
archived results.

Section 5 reuses outputs by default. Explicit `regenerate_figures=True` or
`regenerate_preview=True` creates numbered `__r002`, `__r003`, … outputs and
preserves previous files and validation records. `analysis/visualization_outputs.json`
records current assets, history, checksums and renderer provenance independently
of scientific methodology. Final rendering follows the current preview and saved
rendering settings; archive readiness checks current registrations and checksums.
