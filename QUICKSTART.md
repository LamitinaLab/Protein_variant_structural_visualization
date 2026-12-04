# Protein structural correspondence: quick start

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

Simultaneous movies always use one global rigid structural transformation. Sequential movies use the global fit by default. Site-specific local views require `alignment: local` and explicit `sites.<site>.alignment: local` for each selected site; these views are labeled in the movie. You can change the selected sites and mode in section 5 without repeating scientific analysis. Duration grows by seven seconds per additional sequential site and keeps a five-second final hold.

The optional `animation: {movie_type: detailed}` uses the existing methodology movie renderer for one selected site. Multiple-site movies use the simplified presentation renderer.

## Resume and preservation

Restart the kernel, rerun section 1 with the same YAML, and continue at the next incomplete section. A matching run reuses its cached data and resolved configuration. A different YAML cannot overwrite an existing run. Changes to global defaults do not alter an existing run: its `defaults.yaml`, `resolved_config.yaml`, `config.json`, and `decisions.json` remain in the run. Each movie name includes the run ID, mode, alignment, and selected site positions to avoid collisions. Existing PNPT1, WDR36, and PDHA1 results and JSON configurations remain readable.

If a configured variant or site override fails validation, correct the YAML before scientific analysis. If you need to change an already initialized run's source YAML, use a new run ID or output directory so the prior run stays intact. Historical backups, retired scripts, old configuration templates and retired legacy runs are kept in the sibling `../historical_backups/` directory, with their original paths and SHA-256 checksums recorded in its manifest.
