"""Build the short YAML-driven user notebook without touching completed runs."""
from pathlib import Path
import nbformat as nbf

root=Path(__file__).resolve().parents[1]
md=nbf.v4.new_markdown_cell;code=nbf.v4.new_code_cell
cells=[
md('''# Protein variant structural correspondence

Create a YAML file from `configs/template.yaml`. In section 1, set its path. Execute sections 1–4 in order, inspect each target site, then explicitly enable preview and final rendering in their sections. Existing runs and archives are preserved. See `QUICKSTART.md`.'''),
md('''## 1. Project configuration

Select one YAML file. Its original text, inherited defaults, and fully resolved settings are saved in the run. A repeated execution resumes a matching run. The displayed summary shows grouped target sites and default movie mode before any retrieval.'''),
code('''from IPython.display import display, Markdown
import pandas as pd
from src.yaml_workflow import (open_project, analyze_project, approve_correspondences, choose_visualization,
    figures_and_preview, render_final, validate_project)
from src.workflow import retrieve_inputs, review_science

CONFIG_FILE = 'configs/template.yaml'  # Copy template.yaml and select your project file.

run_dir, config, interpreted = open_project(CONFIG_FILE)
display(pd.DataFrame(interpreted['grouped_sites']))'''),
md('''## 2. Data retrieval and validation

Retrieve the two wild-type UniProt sequences and AlphaFold models once. Every configured reference amino acid is checked against the retrieved human precursor sequence. Mature numbering additionally requires a sequence-verified mapping.'''),
code('''DOWNLOAD_MISSING = True  # Set False when the run already contains cached inputs.
inputs = retrieve_inputs(run_dir, download_missing=DOWNLOAD_MISSING)
display(pd.DataFrame(inputs))'''),
md('''## 3. Sequence and structural analysis

Shared sequence and global structural analyses run once per protein pair. Each unique target site receives independent correspondence, local fit, confidence, and side-chain environment outputs. A completed summary is reused after a kernel restart.'''),
code('''summary = analyze_project(run_dir, download_missing=DOWNLOAD_MISSING)
display(pd.read_csv(run_dir/'analysis/site_comparison.csv'))
display(pd.read_csv(run_dir/'analysis/substitution_interpretation.csv'))
print('Full evidence:', run_dir/'analysis/summary.md')'''),
md('''## 4. Scientific review and per-site approval

Inspect the full evidence and both comparison tables. Add each approved human precursor residue to `APPROVED_SITES`. An unapproved site can remain in the analysis but cannot be rendered.'''),
code('''review = review_science(run_dir)
display(Markdown((run_dir/'analysis/summary.md').read_text(encoding='utf-8')))

APPROVED_SITES = []  # Example: [299, 300], after reviewing each correspondence.
if APPROVED_SITES:
    decisions = approve_correspondences(run_dir, APPROVED_SITES)
else:
    print('No sites approved yet. Edit APPROVED_SITES here after scientific review.')'''),
md('''## 5. Figures and low-resolution preview

Choose all or a subset of approved human precursor sites. `auto` selects single mode for one site and sequential mode for multiple sites. Simultaneous multisite views use one global transformation. Sequential local views require explicit per-site local choices in YAML. This cell does nothing until `GENERATE_PREVIEW=True`.'''),
code('''SELECTED_SITES = config['visualization']['selected_sites']  # Or a list such as [299, 300].
MOVIE_MODE = config['visualization']['mode'] if SELECTED_SITES == config['visualization']['selected_sites'] else 'auto'
ALIGNMENT = config['visualization']['alignment'] if SELECTED_SITES == config['visualization']['selected_sites'] else 'auto'
# You may instead set MOVIE_MODE or ALIGNMENT explicitly here.
GENERATE_PREVIEW = False

if GENERATE_PREVIEW:
    preview_outputs = figures_and_preview(run_dir, SELECTED_SITES, MOVIE_MODE, ALIGNMENT)
    display(preview_outputs)
else:
    print('Preview is off. Review and approve sites in section 4, then enable this cell.')'''),
md('''## 6. Final movie rendering

Review the figures and preview movie first. Then set both switches below to `True`. The final H.264 movie is never rendered by an unedited Run All.'''),
code('''PREVIEW_REVIEW_APPROVED = False
RENDER_FINAL_MOVIE = False

if RENDER_FINAL_MOVIE:
    final_result = render_final(run_dir, preview_review_approved=PREVIEW_REVIEW_APPROVED)
    display(final_result)
else:
    print('Final rendering is off. Approve the preview here before rendering.')'''),
md('''## 7. Output validation and archive handoff

Validate registered figures and final movies. Archiving remains a separate explicit action in `archive_manager.ipynb`.'''),
code('''validation = validate_project(run_dir)
display(validation)'''),
]
book=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Protein variants (.venv Python 3.12)',
    'language':'python','name':'protein-variants'},'language_info':{'name':'python'}})
nbf.validate(book);nbf.write(book,root/'protein_variant_visualization.ipynb')
print(root/'protein_variant_visualization.ipynb',len(cells),'cells')
