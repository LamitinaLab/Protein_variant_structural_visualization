"""Notebook checkpoints for an independent, checksum-verified surface run."""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from math import isfinite
from pathlib import Path
import json
import platform
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Callable

import numpy as np
import pandas as pd
import pyvista as pv
import yaml

from src.structure_utils import write_json
from src.surface_chemistry import CHEMISTRY_PROVENANCE, annotate_residues, annotate_vertices
from src.surface_geometry import model_atoms, residue_exposure, solvent_accessible_mesh, vertex_ownership
from src.surface_inputs import (INPUT_PROVENANCE, acquire_model, canonical_accession, digest, input_names,
                                validate_model, verify_replay_source)


SURFACE_SCHEMA = 1
METHODOLOGY = 'solvent_accessible_expanded_spheres/1.0.0'
# Workflow bytes at Milestone 1 (3366e34), for LF and CRLF checkouts.
_LEGACY_WORKFLOW_HASHES = ('6766fd02171c2bbca5de45ddca5bfb346350edc605708c43eeb9fed24c7d50ca',
                           'a9944df2f6c1865535bc6b627ce3d2856e6aa429103b2999cc6083f978484906')


@dataclass(frozen=True)
class SurfaceSettings:
    accession: str
    probe_A: float = 1.4
    grid_spacing_A: float = 0.4
    max_grid_MiB: int = 512
    sasa_samples: int = 200
    reference_samples: int = 960
    area_relative_tolerance: float = 0.05
    ownership_tolerance_A: float = 0.05
    low_confidence_plddt: float = 70.0

    def __post_init__(self):
        object.__setattr__(self, 'accession', canonical_accession(self.accession))
        for name in ('max_grid_MiB', 'sasa_samples', 'reference_samples'):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be a positive integer.')
        for name in ('probe_A', 'grid_spacing_A', 'area_relative_tolerance',
                     'ownership_tolerance_A', 'low_confidence_plddt'):
            value = getattr(self, name)
            if type(value) not in (int, float) or not isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive.')
        if self.reference_samples <= self.sasa_samples:
            raise ValueError('Reference sampling must exceed the reported SASA sampling density.')
        if self.area_relative_tolerance >= 1 or self.low_confidence_plddt > 100:
            raise ValueError('Area tolerance must be below 1 and the pLDDT threshold at most 100.')


def _fingerprint(value: dict) -> str:
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _software(packages: tuple[str, ...]) -> dict:
    result = {}
    for name in packages:
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def _check_payload(directory: Path, checksums: dict, names: tuple[str, ...]) -> None:
    if set(checksums) != set(names):
        raise ValueError(f'Unexpected payload inventory in {directory}.')
    for name in names:
        path = directory / name
        if path.is_symlink() or not path.is_file() or digest(path) != checksums[name]:
            raise ValueError(f'Missing or checksum-mismatched surface artifact: {path}')


class SurfaceRun:
    """One independently frozen analysis, with verified checkpoints for notebook replay."""

    def __init__(self, root: Path | str, settings: SurfaceSettings, *, progress: bool = True):
        self.root = Path(root).resolve()
        self.settings = settings
        self.progress = progress
        self.scientific_software = _software(('biopython', 'numpy', 'scipy', 'pandas', 'vtk', 'pyvista'))
        source_dir = Path(__file__).resolve().parent
        self.source_sha256 = {name: digest(source_dir / name) for name in
                              ('surface_inputs.py', 'surface_geometry.py', 'surface_workflow.py',
                               'surface_chemistry.py', 'structure_utils.py')}
        self.geometry_source = {name: self.source_sha256[name] for name in
                                ('surface_inputs.py', 'surface_geometry.py', 'structure_utils.py')}
        self.chemistry_source = dict(conventions=CHEMISTRY_PROVENANCE,
                                     source_sha256=self.source_sha256['surface_chemistry.py'])
        self.frozen = dict(schema_version=SURFACE_SCHEMA, methodology=METHODOLOGY, settings=asdict(settings),
                           coordinate_frame='Original AlphaFold Cartesian coordinates in angstroms',
                           surface_definition='Solvent-accessible boundary of the union of probe-expanded atomic spheres',
                           cavity_policy='Retain all boundary components, including sealed cavities',
                           atomic_radii='Bio.PDB.SASA.ATOMIC_RADII for the validated PDB atoms')
        self.config_file = self.root / 'surface_config.yaml'
        for ancestor in (self.root, *self.root.parents):
            if (ancestor.name.casefold() == 'archive' or (ancestor / 'config.json').is_file()
                    or (ancestor / 'manifest.json').is_file() or (ancestor / 'working_copy.json').is_file()
                    or (ancestor != self.root and (ancestor / 'surface_config.yaml').is_file())):
                raise ValueError('Choose a dedicated surface output directory outside existing correspondence runs and archives.')
        if self.config_file.is_symlink():
            raise ValueError('Surface configuration must be owned by its run directory.')
        if self.config_file.exists():
            if yaml.safe_load(self.config_file.read_text(encoding='utf-8')) != self.frozen:
                raise ValueError(f'{self.root} has different frozen settings. Choose a new surface run directory.')
        else:
            if self.root.exists() and any(self.root.iterdir()):
                raise ValueError(f'Choose a new surface run directory. {self.root} already contains files.')
            self.root.mkdir(parents=True, exist_ok=True)
            with self.config_file.open('x', encoding='utf-8') as stream:
                yaml.safe_dump(self.frozen, stream, sort_keys=False)
        self._stages = {}
        self._stage_paths = {}

    def _stage(self, name: str, dependencies: dict, names: tuple[str, ...], build: Callable[[Path], None],
               *, versioned: bool = False) -> Path:
        def fingerprint(deps):
            return _fingerprint(dict(schema_version=SURFACE_SCHEMA, methodology=METHODOLOGY,
                                     stage=name, dependencies=deps))

        identity = fingerprint(dependencies)
        target = self.root / (f'{name}-{identity[:12]}' if versioned else name)
        if target.is_symlink():
            raise ValueError(f'Surface stage cannot be a symlink: {target}')
        if not target.exists():
            started = perf_counter()
            with TemporaryDirectory(prefix=f'.{name}_', dir=self.root) as temporary:
                directory = Path(temporary) / name
                directory.mkdir()
                build(directory)
                write_json(directory / 'stage.json', dict(fingerprint=identity,
                           sha256={file: digest(directory / file) for file in names},
                           elapsed_seconds=perf_counter() - started))
                try:
                    directory.rename(target)
                except OSError:
                    if not target.is_dir() or target.is_symlink():
                        raise
                    # A concurrent process published the checkpoint. Its
                    # dependencies and checksums are verified below.
        record = _read_json(target / 'stage.json')
        accepted = {identity}
        if name in ('residues', 'surface'):
            accepted.update(fingerprint(dependencies | {'source': self.geometry_source | {'surface_workflow.py': old}})
                            for old in _LEGACY_WORKFLOW_HASHES)
        if record.get('fingerprint') not in accepted:
            raise ValueError(f'{name} dependencies differ from the saved artifacts. Choose a new surface run directory.')
        _check_payload(target, record['sha256'], names)
        self._stages[name] = record
        self._stage_paths[name] = target
        return target

    def inputs(self, source: Path | str | None = None, *, offline: bool = False) -> tuple[dict, dict]:
        """Acquire once, then validate the locally frozen bytes on every resume."""
        accession = self.settings.accession
        has_cache = (self.root / 'inputs').exists()
        source_path = Path(source) if source else None
        directory = self._stage('inputs', dict(accession=accession), (*input_names(accession), INPUT_PROVENANCE),
                                lambda path: acquire_model(path, accession, source=source_path, offline=offline))
        provenance = _read_json(directory / INPUT_PROVENANCE)
        _check_payload(directory, provenance['sha256'], input_names(accession))
        if has_cache and source_path is not None:
            verify_replay_source(source_path, accession, provenance['sha256'])
        self.protein, model = validate_model(directory, accession)
        if model != provenance['model']:
            raise ValueError('Validated model differs from the frozen input provenance.')
        self.atoms = model_atoms(self.protein)
        self.provenance = provenance
        return self.protein, provenance

    def exposure(self) -> tuple[pd.DataFrame, dict]:
        """Write baseline residue annotations and the independent reference total."""
        if 'inputs' not in self._stages:
            raise ValueError('Validate inputs before calculating exposure.')
        cfg = self.settings
        dependencies = dict(inputs=self.provenance['sha256'], software=self.scientific_software,
                            source=self.geometry_source, probe=cfg.probe_A, samples=cfg.sasa_samples,
                            reference_samples=cfg.reference_samples, confidence=cfg.low_confidence_plddt)

        def build(directory):
            table, totals = residue_exposure(self.protein, cfg.probe_A, cfg.sasa_samples,
                                             cfg.reference_samples, cfg.low_confidence_plddt, self.progress)
            table.to_csv(directory / 'residues.csv', index=False, float_format='%.10g')
            write_json(directory / 'exposure.json', totals)

        directory = self._stage('residues', dependencies, ('residues.csv', 'exposure.json'), build)
        self.residues = pd.read_csv(directory / 'residues.csv')
        self.exposure_summary = _read_json(directory / 'exposure.json')

        def build_chemistry(target):
            # Preserve the exact serialized baseline values in the extended CSV.
            baseline = pd.read_csv(directory / 'residues.csv', dtype=str)
            annotate_residues(baseline).to_csv(target / 'residues.csv', index=False)

        self.residue_export = self._stage('residue_chemistry',
                                          dict(baseline=self._stages['residues']['sha256'], **self.chemistry_source),
                                          ('residues.csv',), build_chemistry, versioned=True) / 'residues.csv'
        self.annotated_residues = pd.read_csv(self.residue_export)
        return self.annotated_residues.copy(), self.exposure_summary.copy()

    def surface(self) -> tuple[pv.PolyData, dict]:
        """Generate and validate the annotated SAS against independent exposure."""
        if 'residues' not in self._stages:
            raise ValueError('Calculate and validate exposure before building its annotated surface.')
        cfg = self.settings
        atoms = self.atoms
        dependencies = dict(exposure=self._stages['residues']['sha256'], inputs=self.provenance['sha256'],
                            settings=asdict(cfg), software=self.scientific_software, source=self.geometry_source)

        def build(directory):
            radii = atoms.radii + cfg.probe_A
            mesh, grid = solvent_accessible_mesh(atoms.coordinates, radii, cfg.grid_spacing_A,
                                                 cfg.max_grid_MiB * 2**20, self.progress)
            owners = vertex_ownership(mesh.points, atoms, radii, cfg.grid_spacing_A,
                                      cfg.ownership_tolerance_A, self.progress)
            for name, values in owners.items():
                mesh.point_data[name] = values
            rows = self.residues.set_index('canonical_residue').loc[owners['canonical_residue']]
            for name in ('sasa_A2', 'rsa', 'plddt', 'low_confidence'):
                mesh.point_data[name] = rows[name].to_numpy()
            mesh.field_data['definition'] = [self.frozen['surface_definition']]
            mesh.field_data['coordinates'] = ['angstroms, original AlphaFold frame']
            mesh.field_data['cavities'] = [self.frozen['cavity_policy']]
            mesh.field_data['accession'] = [cfg.accession]
            mesh.field_data['model_entry_id'] = [self.provenance['model']['entry_id']]
            mesh.field_data['model_version'] = [self.provenance['model']['version']]
            mesh.field_data['probe_radius_A'] = [cfg.probe_A]
            mesh.field_data['grid_spacing_A'] = [cfg.grid_spacing_A]
            atom_table = pd.DataFrame(dict(atom_id=np.arange(len(atoms.names)), chain=atoms.chain,
                                           canonical_residue=atoms.residues, atom_name=atoms.names,
                                           element=atoms.elements, radius_A=atoms.radii,
                                           expanded_radius_A=radii, x_A=atoms.coordinates[:, 0],
                                           y_A=atoms.coordinates[:, 1], z_A=atoms.coordinates[:, 2]))
            atom_table.to_csv(directory / 'atoms.csv', index=False, float_format='%.9g')

            area = float(mesh.area)
            reference = self.exposure_summary['higher_sampling_total_A2']
            delta = abs(area - reference) / reference
            edge_count = mesh.extract_feature_edges(boundary_edges=True, non_manifold_edges=True,
                                                     feature_edges=False, manifold_edges=False).n_cells
            residual = float(np.max(np.abs(owners['sphere_residual_A'])))
            checks = dict(nonempty_finite_triangle_mesh=bool(mesh.is_all_triangles and np.isfinite(area) and area > 0
                                                            and np.isfinite(mesh.points).all()),
                          closed_manifold_edges=edge_count == 0,
                          reference_area_agreement=delta <= cfg.area_relative_tolerance,
                          vertex_residual_within_two_voxels=residual <= 2 * cfg.grid_spacing_A)
            validation = dict(passed=all(checks.values()), checks=checks, mesh_area_A2=area,
                              mesh_vs_reference_relative_error=delta,
                              mesh_area_relative_tolerance=cfg.area_relative_tolerance,
                              vertices=mesh.n_points, triangles=mesh.n_cells, problematic_edges=edge_count,
                              max_abs_sphere_residual_A=residual,
                              vertices_with_atom_ties=int(np.sum(owners['atom_candidate_count'] > 1)),
                              vertices_with_residue_ties=int(np.sum(owners['ambiguous_residue'])),
                              mesh_vtk_memory_KiB=mesh.GetActualMemorySize(), grid=grid, **self.exposure_summary)
            mesh.save(directory / 'surface.vtp')
            write_json(directory / 'validation.json', validation)

        directory = self._stage('surface', dependencies, ('surface.vtp', 'atoms.csv', 'validation.json'), build)
        self.validation = _read_json(directory / 'validation.json')
        if not self.validation['passed']:
            raise ValueError(f'Surface failed validation. Review {directory / "validation.json"} before viewing or exporting.')

        def build_chemistry(target):
            mesh = pv.read(directory / 'surface.vtp')
            annotate_vertices(mesh, self.annotated_residues)
            mesh.save(target / 'surface.vtp')

        self.mesh_export = self._stage('surface_chemistry',
                                        dict(baseline=self._stages['surface']['sha256'],
                                             residues=self._stages['residue_chemistry']['sha256'],
                                             **self.chemistry_source),
                                        ('surface.vtp',), build_chemistry, versioned=True) / 'surface.vtp'
        self.mesh = pv.read(self.mesh_export)
        return self.mesh, self.validation.copy()

    def export(self) -> Path:
        """Seal the artifact inventory after checking all scientific outputs again."""
        if not getattr(self, 'validation', {}).get('passed'):
            raise ValueError('A validated surface is required before export.')
        config = yaml.safe_load(self.config_file.read_text(encoding='utf-8'))
        if config != self.frozen:
            raise ValueError('Surface configuration was modified during analysis.')
        checksums = {'surface_config.yaml': digest(self.config_file)}
        for stage in ('inputs', 'residues', 'surface', 'residue_chemistry', 'surface_chemistry'):
            path = self._stage_paths[stage]
            record = self._stages[stage]
            _check_payload(path, record['sha256'], tuple(record['sha256']))
            if record != _read_json(path / 'stage.json'):
                raise ValueError(f'{stage} checkpoint metadata changed during analysis.')
            checksums[f'{path.name}/stage.json'] = digest(path / 'stage.json')
            checksums.update({f'{path.name}/{name}': checksum for name, checksum in record['sha256'].items()})

        def build(directory):
            write_json(directory / 'manifest.json', dict(schema_version=SURFACE_SCHEMA, methodology=METHODOLOGY,
                       created_utc=datetime.now(timezone.utc).isoformat(), model=self.provenance['model'],
                       software=self.scientific_software | _software(('trame', 'ipywidgets', 'jupyter-client')),
                       python=platform.python_version(), platform=platform.platform(),
                       source_sha256=self.source_sha256, artifact_sha256=checksums,
                       stages=self._stages, validation=self.validation, surface_chemistry=CHEMISTRY_PROVENANCE,
                       residue_csv=self.residue_export.relative_to(self.root).as_posix(),
                       annotated_vtp=self.mesh_export.relative_to(self.root).as_posix()))

        return self._stage('report', dict(payload=checksums, source=self.source_sha256),
                           ('manifest.json',), build, versioned=True) / 'manifest.json'
