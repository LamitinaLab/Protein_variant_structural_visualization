# Protein structural correspondence: quick start

## AlphaFold Server complex analysis

1. Place a completed Server ZIP or its extracted directory under `inputs/AlphaFold3/`. Supply one Server v3 job request and its ranked `model_<N>.cif`, `summary_confidences_<N>.json`, and `full_data_<N>.json` triplets. Nested directories are supported. The importer inventories bundled terms, MSAs, and template files. Local AlphaFold 3 output uses a different layout.
2. Open `protein_complex_analysis.ipynb` with the project kernel. Set `INPUT_PATH` and a unique `RUN_ID`. `CHAIN_NAMES` and `EXPECTED_ACCESSIONS` are optional mappings keyed by mmCIF label chain ID. `UNIPROT_RECORDS` supplies local canonical UniProt JSON records keyed by accession. If a record is unavailable, the notebook reports submitted-sequence validation separately from canonical validation.
3. Choose `SELECTED_MODEL` by zero-based Server rank. Set `PAE_CHAIN_PAIR` to two label chain IDs or use the first two chains by default. Set `CONTACT_DISTANCE_ANGSTROM` for a heavy-atom cutoff, inclusive at the stated distance. Set `TARGET_CHAIN` and `TARGET_RESIDUE` with mmCIF label IDs, or set both to `None` to skip target inspection.
4. Run the eight sections in order. Set `LAUNCH_INTERACTIVE_VIEWER=True` to use the 3D viewer. Its Trame controls support right-click picking, rank and color changes, isolated-chain surfaces, chain visibility and opacity, and residue close-ups. Native uses the keyboard controls shown in its window. To change a cutoff in the notebook, rerun section 5 and refresh the viewer. The Trame **Apply cutoff** control updates contacts in the open viewer.
5. Review the run under `RUNS_ROOT`. The manifest checksums the Milestone 1 validation tables, bundled terms, interface counts, residue contacts, optional target contacts, and all figures. PAE is exported in PNG and PDF. Molecular PNGs are rendered offscreen with `FIGURE_RESOLUTION` and `FIGURE_BACKGROUND`. Use a new run ID for changed inputs or export settings. If Windows denies access, close applications using the destination or select a writable `RUNS_ROOT` and a new `RUN_ID`.

Trame uses the optional PyVista Jupyter extras (`pyvista[jupyter]`) in the project kernel. The default offscreen exports and native viewer use the base requirements.

The Trame notebook view uses the available output width and `VIEWER_HEIGHT_PX`. Live confidence and geometric counts appear above the view, and residue contacts appear below it. `RENDER_SETTINGS` controls ball and stick dimensions, contact-line thickness and dashes, selected-contact distance labels, and close-up context opacity. The default surface grid is 0.6 Å. A finer grid such as 0.4 Å increases mesh resolution and memory use. Smooth shading changes lighting through vertex normals.

Server ranks use the zero-based filename index. pTM reports predicted global accuracy, ipTM describes relative chain placement, and atomic pLDDT describes local model confidence. Confidence and geometric contacts characterize the prediction. Experimental interaction and binding affinity require separate evidence. PAE is directed and measured in Å. Rows specify alignment-reference tokens and columns specify scored tokens. In `token_mapping.csv` the zero-based `token_index` indexes the original full-data matrix. The mapping preserves label and author residue IDs, insertion codes, observed status, and verified canonical positions.

Cartoons and contact tables use mmCIF Cα pLDDT. Surface coloring uses mmCIF pLDDT of the heavy atom assigned to each face of the isolated chain's solvent-accessible mesh. Confidence colors use [90, 100] blue, [70, 90) cyan, [50, 70) yellow, and [0, 50) orange. Contact lines represent closest atom pairs. The parser retains the original CIF and JSON values and allows the observed 0.10-point format difference in its atom order check. Jobs without a declared model count may lack a final rank without a detectable gap. Use the results for noncommercial academic analysis under the applicable terms. [Server confidence documentation](https://www.ebi.ac.uk/training/online/courses/alphafold/alphafold-3-and-alphafold-server/alphafold-server-your-gateway-to-alphafold-3/interpreting-results-from-alphafold-server/) · [Output terms](https://alphafoldserver.com/output-terms)

## Structural correspondence workflow

1. Open `protein_variant_visualization.ipynb` in VS Code. Select the **Protein variants (.venv Python 3.12)** kernel. On a new machine, install `requirements.txt` into that environment.
2. Copy `configs/template.yaml` to a new file in `configs/`. Enter the two genes, UniProt accessions, variants, and numbering convention. Set `CONFIG_FILE` in notebook section 1 to that file. Execute section 1 and check the interpreted site summary.
3. Execute sections 2 and 3. Retrieval validates every human reference amino acid; analysis performs shared protein-pair work once and site-specific work once per unique residue. Read `analysis/summary.md`, `site_comparison.csv`, and `substitution_interpretation.csv`.
4. In section 4, list the human precursor positions you approve in `APPROVED_SITES`, then execute the cell. Correspondence approval is independent for each site.
5. In section 5, select all approved sites or a list of positions. Choose `MOVIE_MODE='single'`, `'simultaneous'`, or `'sequential'`, or leave `auto`. For one selected site, `auto` chooses single; for multiple sites it chooses sequential. Set `GENERATE_PREVIEW=True` and execute section 5. Inspect the figures and low-resolution preview.
6. In section 6, set `PREVIEW_REVIEW_APPROVED=True` and `RENDER_FINAL_MOVIE=True`, then execute it. This is the only cell that renders a full-resolution movie. Section 7 validates completed outputs.
7. Open `archive_manager.ipynb`, point `ACTIVE_RUN_DIRECTORY` at the run directory printed in section 1, inspect its dry run, and explicitly enable archive creation. New runs are created by the main YAML notebook; the archive notebook only archives, validates, browses and restores completed runs.

## Minimal project YAML

```yaml
human:
  gene: PDHA1
  uniprot: P08559
model:
  species: Caenorhabditis elegans
  gene: pdha-1
  uniprot: P52899
  display_name: C. elegans
variants:
  - R378C
  - R378H
numbering: precursor
```

Variants use one-letter missense notation (`R378C`) or single-residue deletion notation (`V642del`). Multiple alternatives, including a substitution and deletion at one reference site, share an analysis. Variants at distinct sites each receive independent local analysis. Each listed variant is independent; the pipeline does not infer a combined mutant or haplotype.

## Optional settings

`configs/defaults.yaml` contains the global sequence, structure, appearance, and movie defaults. Override only settings you need in the project YAML. Example:

```yaml
sites:
  R378:
    model_residue: 372
    model_reference: R
    model_variants: [R372C, R372H]
    domains: {human: [32, 390], model: [30, 397]}
    mature_aliases: [R349C, R349H]
visualization: {mode: sequential, sites: all, alignment: global}
experimental_pdbs: [3EXE]
interface_analysis: false
```

Per-site overrides are checked against retrieved sequence correspondence. An override never silently changes the mapped residue. For `numbering: mature`, each site needs `precursor_residue` and `reference_sequence`, a local FASTA file containing the mature reference protein. Section 2 aligns that sequence to the retrieved precursor and verifies the mapping; it never assumes a fixed offset. The FASTA is copied into the run for reproducibility.

Simultaneous movies always use one global rigid structural transformation. Sequential movies use the global fit by default. Site-specific local views require `alignment: local` and explicit `sites.<site>.alignment: local` for each selected site; these views are labeled in the movie. You can change the selected sites and mode in section 5 without repeating scientific analysis. Existing sequential modes grow by seven seconds per additional site; `approved_local` uses longer local holds and global return transitions.

For different approved local fits in one sequential preview, set
`MOVIE_MODE='sequential'` and `ALIGNMENT='approved_local'` in Section 5b (or use
`visualization: {mode: sequential, sites: all, alignment: approved_local}` in a new
YAML run). First record each selected site's exact `local:SOURCE:WINDOW` fit in
Section 4b. The movie moves from the global comparison to each local fit, holds
the highlighted wild-type residues, and returns to global context between sites.
Its filenames identify the mode and selected sites; saved provenance records the
exact fit IDs and transform checksums. Existing visualizations remain preserved.

### Optional interactive viewer

After Section 5a, the optional Section 5b viewer cell can explore saved results
without rerunning analysis or creating a movie. Set `LAUNCH_INTERACTIVE_VIEWER`
to `True`, then choose `VIEWER_SITES`, `VIEWER_ALIGNMENT`, and
`VIEWER_BACKEND='auto'`, `'trame'`, or `'native'`. The viewer supports free
rotation, zoom and pan, human/model visibility and opacity, labels, full-protein
and close-up views, saved-fit switching, camera reset, and PNG screenshots. The
notebook control panel exposes these actions without additional Python cells and
lists only transformations permitted by the saved approvals.

Use `VIEWER_ALIGNMENT='approved_local'` only after each selected site has an
explicit Section 4b local-fit approval. Each site receives its own saved
transformation applied to the original model coordinates; independently fitted
local views are not merged into one rigid superposition. A single-site interactive
viewer may use its approved local fit; movie mode still requires sequential mode.
Glycine is highlighted
using its real backbone atoms because it has no heavy side chain.

The standard requirements already include PyVista. For an embedded notebook view,
install the optional backend once in the active environment:

```bash
python -m pip install "pyvista[jupyter]"
```

If Trame is unavailable or unreliable in VS Code, use `VIEWER_BACKEND='native'`
for a PyVista window. Close it with `interactive_viewer.close()` before rerunning
the cell.

The optional `animation: {movie_type: detailed}` uses the existing methodology movie renderer for one selected site. Multiple-site movies use the simplified presentation renderer.

## Resume and preservation

Restart the kernel, rerun section 1 with the same YAML, and continue at the next incomplete section. A matching run reuses its cached data and resolved configuration. A different YAML cannot overwrite an existing run. Changes to global defaults do not alter an existing run: its `defaults.yaml`, `resolved_config.yaml`, `config.json`, and `decisions.json` remain in the run. Each movie name includes the run ID, mode, alignment, and selected site positions to avoid collisions. Existing PNPT1, WDR36, and PDHA1 results and JSON configurations remain readable.

If a configured variant or site override fails validation, correct the YAML before scientific analysis. If you need to change an already initialized run's source YAML, use a new run ID or output directory so the prior run stays intact. Historical backups, retired scripts, old configuration templates and retired legacy runs are kept in the sibling `../historical_backups/` directory, with their original paths and SHA-256 checksums recorded in its manifest.
# Scientific methodology 3.0

New JSON and YAML analyses share one scientific engine. Existing results remain
readable through review tools; Section 3 refuses to resume an incompatible or
unversioned analysis. Initialize a separate run and reuse cached inputs to reanalyze.

Review positional correspondence, exact/non-gap sequence sensitivity, independent
structural correspondence, global/domain support, all local fitting results, reference
conservation and biological suitability separately. A valid fit is not automatic
approval or evidence of equivalent biological effects. Each local window is reported
for `sequence`, `tm_align` and `consensus`; target assignments remain fixed.

Section 4 positional approvals permit global visualization, including when local
fitting fails. Section 5 `alignment='auto'` now selects global. For a local view,
review and approve an exact method/window in `FIT_APPROVALS`, for example
`{378: 'local:tm_align:5'}`, then select that same alignment in Section 5.
`local` explicitly selects the legacy-named sequence fit; `domain` requires a saved
domain transform. Explicit source/window and domain views use single-site mode.
No method is selected by lowest RMSD. Structural and consensus fits reuse TM-align
correspondence and must not be called independent validation of that correspondence.

`analysis/methodology.json` records component versions, resolved settings, source
hashes/revision/dirty state and input checksums. These also accompany summaries,
resolved YAML snapshots and new archive manifests.

## Compact notebook review and presentation

Restart the kernel after updating the source modules. Section 3 displays grouped
tables instead of the wide CSV; the complete CSV/JSON outputs remain available.
Section 4 reviews all configured windows for sequence, TM-align and consensus fits,
with coverage, geometry and rejection reasons in separate tables. Section 4b is
a separate approval cell: `APPROVED_SITES=[]` and `FIT_APPROVALS={}` submit nothing
by default, and recorded decisions are displayed explicitly. Empty inputs leave
previously recorded decisions unchanged; they do not revoke approvals.

Run the Section 5 alignment-list cell before selecting a preview. A valid identifier
is not an approval. Select the exact approved source/window, such as
`ALIGNMENT='local:tm_align:5'`. Audience-facing movie text uses the readable label
"Local TM-align-derived superposition (±5 residues)". Existing output files are
preserved. Section 5's `REGENERATE_PREVIEW=True` creates a new numbered preview;
`REGENERATE_FIGURES=True` requests a new figure package. Both default to `False`.

Existing saved reports are not rewritten automatically. `review_science(run_dir)`
renders the current shared tables from existing JSON without recomputing science
or modifying that run. Stored notebook outputs are historical until cells are rerun.

## Regenerating visualization outputs

Keep `GENERATE_PREVIEW=True` to execute Section 5, then enable either regeneration
control as needed. Scientific analysis and correspondence/fit approvals are reused.
New output names receive `__r002`, `__r003`, …; previous outputs remain in place.
The current figure package and preview are recorded in
`analysis/visualization_outputs.json`, `decisions.json` and `resolved_config.yaml`.
Turn the regeneration controls off after producing the comparison you want.

Reuse warns when renderer version/source hashes differ, or provenance is unknown
for older outputs. It does not silently rerender. Regeneration resets preview
approval and supersedes the previous final movie registration. Review the new
current outputs and explicitly approve Section 6 again. A known renderer change
since preview generation blocks final rendering until a new preview is reviewed.
Final rendering uses the current preview's saved rendering settings and creates
a versioned final movie; repeated final execution validates and reuses that final.

Historical outputs retain explicit archive roles. Readiness checks current
registrations, generations, checksums and preview approval. If a previously finalized
visualization is regenerated, archiving waits for a new approved final. Science-only
runs without a final movie remain supported. Previews remain review assets excluded
from archives by default; their provenance and the final's preview checksum remain recorded.
