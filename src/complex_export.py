"""Atomic, checksum-verified exports of confidence, contacts, and figures."""

from contextlib import contextmanager
from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path
import platform
import re
from shutil import copyfile, rmtree
from tempfile import TemporaryDirectory
from uuid import uuid4

import pandas as pd

from src.complex_contacts import ComplexContacts, ResidueKey, is_heavy, residue_key
from src.complex_geometry import SURFACE_PROBE_ANGSTROM
from src.complex_inputs import digest, json_data
from src.complex_plots import pae_chain_pair, pae_color_max, pae_plot_directions, plot_pae
from src.complex_viewer import COLOR_MODES, ComplexRenderSettings, export_structure_figures
from src.complex_workflow import export_complex


@contextmanager
def _staging_directory(parent):
    # On Windows, tempfile's owner-only directory can pass its ACL to children.
    # Use the run root's normal inheritance before publishing by same-volume rename.
    staging = parent / f'.af3_stage_{uuid4().hex[:12]}'
    staging.mkdir()
    try:
        yield staging
    finally:
        if (staging.exists() and not staging.is_symlink() and not staging.is_junction()
                and staging.resolve().parent == parent.resolve()):
            rmtree(staging)


def _existing_run(directory, provenance, derived):
    manifest = directory / 'manifest.json'
    if manifest.is_symlink() or not manifest.is_file():
        raise FileExistsError(f'Run directory already exists without a manifest: {directory}. Choose a new run ID.')
    existing = json_data(manifest.read_bytes(), manifest.name)
    if not isinstance(existing, dict) or existing.get('milestone_2') != provenance:
        raise FileExistsError(f'Existing run has different provenance: {directory}. Choose a new run ID.')
    artifacts = existing.get('sha256')
    if not isinstance(artifacts, dict) or set(artifacts) != derived:
        raise ValueError('Existing run manifest has an unexpected artifact inventory.')
    for name, checksum in artifacts.items():
        artifact = directory / name
        if artifact.is_symlink() or not artifact.is_file() or digest(artifact) != checksum:
            raise ValueError(f'Existing output failed checksum verification: {artifact}.')
    return directory


def export_complex_run(contacts: ComplexContacts, run_id: str, *, model_rank: int,
                       pair: tuple[str, str] | None = None, target: ResidueKey | None = None,
                       runs_root='runs/alphafold3', resolution=(2000, 1500), background='white',
                       pae_dpi=300, progress=False, render_settings=None) -> Path:
    """Publish one selected rank's figures and all ranks' contact tables with the Milestone 1 artifacts."""
    if not isinstance(run_id, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', run_id):
        raise ValueError('Run ID may contain letters, numbers, underscores and hyphens.')
    if type(pae_dpi) is not int or pae_dpi <= 0:
        raise ValueError('PAE resolution must be a positive integer in dots per inch.')
    analysis = contacts.analysis
    settings = render_settings if render_settings is not None else ComplexRenderSettings()
    model = contacts.model(model_rank)
    pair = pae_chain_pair(model, pair)
    vmax = pae_color_max(analysis)
    directions = tuple(pae_plot_directions(pair))
    if target is not None and target not in model.structure.residues:
        raise ValueError(f'Unknown target label chain and residue ID: {target!r}.')
    target_observed = target is not None and any(
        residue_key(atom.residue) == target and is_heavy(atom) for atom in model.structure.atoms)

    path = Path(__file__).parent
    source_names = ('complex_inputs.py', 'complex_structure.py', 'complex_confidence.py', 'complex_workflow.py',
                    'complex_contacts.py', 'complex_plots.py', 'complex_geometry.py', 'complex_viewer.py',
                    'complex_export.py', 'rendering.py', 'surface_geometry.py', 'config.py')
    provenance = dict(schema_version=2, run_id=run_id, input_archive_sha256=analysis.validation['archive_sha256'],
                      input_inventory_sha256=analysis.validation['member_inventory_sha256'],
                      reference_and_display_settings=analysis.validation['chain_identities'],
                      terms_notice=analysis.validation['terms_notice'], model_rank=model_rank,
                      pae_pair=list(pair) if pair is not None else None, pae_limits_A=[0.0, vmax], pae_dpi=pae_dpi,
                      pae_axes='rows aligned, columns scored; original token order',
                      contact_distance_A=contacts.distance_A, contact_rule='heavy atom distance <= cutoff',
                      target=list(target) if target is not None else None, target_observed=target_observed,
                      molecular_resolution_px=list(resolution), molecular_background=background,
                      molecular_representation='cartoon', structural_plddt='mmCIF C-alpha atoms for cartoons',
                      viewer_surface_probe_A=SURFACE_PROBE_ANGSTROM,
                      viewer_surface_grid_spacing_A=settings.surface_spacing_A, render_settings=asdict(settings),
                      platform=platform.system(), python=platform.python_version(),
                      software={name: version(name) for name in ('biopython', 'biotite', 'numpy', 'scipy', 'pandas',
                                                                 'matplotlib', 'pyvista', 'vtk', 'pillow', 'tqdm')},
                      source_sha256={name: digest(path / name) for name in source_names})
    expected = {'model_confidence.csv', 'chain_sequences.csv', 'token_mapping.csv', 'input_inventory.csv',
                'validation.json', 'interface_counts.csv', 'residue_contacts.csv'}
    expected.update(f'{name}.{ext}' for name, _ in directions for ext in ('png', 'pdf'))
    expected.update(f'complex_{mode}.png' for mode in COLOR_MODES)
    if analysis.terms is not None:
        expected.add('terms_of_use.md')
    if target is not None:
        expected.add('target_contacts.csv')
    if target_observed:
        expected.add('complex_target.png')

    directory = Path(runs_root).resolve() / run_id
    try:
        if directory.is_symlink() or directory.is_junction() or directory.resolve().is_relative_to(analysis.input_path):
            raise ValueError('Choose a run directory outside the original input directory.')
        if directory.exists():
            return _existing_run(directory, provenance, expected)
        directory.parent.mkdir(parents=True, exist_ok=True)
        with _staging_directory(directory.parent) as staging:
            with TemporaryDirectory(prefix='.af3_base_', dir=directory.parent) as temp:
                baseline = export_complex(analysis, run_id, temp)
                for artifact in baseline.iterdir():
                    copyfile(artifact, staging / artifact.name)
            contacts.summary(progress=progress).to_csv(staging / 'interface_counts.csv', index=False, lineterminator='\n')
            pairs = pd.concat([contacts.table(rank) for rank in contacts.models], ignore_index=True)
            pairs.to_csv(staging / 'residue_contacts.csv', index=False, lineterminator='\n')
            if target is not None:
                selected = pd.concat([contacts.table(rank, target) for rank in contacts.models], ignore_index=True)
                selected.to_csv(staging / 'target_contacts.csv', index=False, lineterminator='\n')
            for name, direction in directions:
                figure = plot_pae(model, contacts.names, direction=direction, vmax=vmax)
                figure.savefig(staging / f'{name}.png', dpi=pae_dpi)
                figure.savefig(staging / f'{name}.pdf', dpi=pae_dpi, metadata={'CreationDate': None})
            export_structure_figures(contacts, model_rank, staging, target=target, resolution=resolution,
                                     background=background, progress=progress, settings=settings)
            manifest = staging / 'manifest.json'
            original = json_data(manifest.read_bytes(), manifest.name)
            actual = {artifact.name for artifact in staging.iterdir()} - {manifest.name}
            if expected != actual:
                raise RuntimeError(f'Exported artifact inventory differs from the planned inventory: {expected ^ actual}.')
            original.update(milestone_2=provenance, sha256={name: digest(staging / name) for name in sorted(actual)})
            manifest.write_text(json.dumps(original, indent=2, sort_keys=True, allow_nan=False), encoding='utf-8')
            try:
                staging.rename(directory)
            except OSError:
                if directory.exists():
                    return _existing_run(directory, provenance, expected)
                raise
    except PermissionError as exc:
        raise PermissionError(f'Cannot access or publish AlphaFold output at {directory}. Close applications using '
                              'that location, or choose a new RUN_ID and a writable RUNS_ROOT in section 1.') from exc
    return directory
