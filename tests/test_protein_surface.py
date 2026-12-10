"""Numerical and offline regression gates for the single-accession workflow."""

from io import BytesIO
from pathlib import Path
from shutil import copyfile, copytree
import json
import sys

from Bio.PDB import Atom, Chain, Model, Residue, ShrakeRupley
from Bio.PDB.SASA import ATOMIC_RADII
from nbclient import NotebookClient
import nbformat
import numpy as np
import pytest
import pandas as pd
import pyvista as pv

from src.structure_utils import write_json
from src.surface_geometry import SurfaceAtoms, solvent_accessible_mesh, vertex_ownership
from src.surface_inputs import digest, input_names, validate_model
from src.surface_workflow import SurfaceRun, SurfaceSettings, _LEGACY_WORKFLOW_HASHES


REPO = Path(__file__).resolve().parents[1]
FIXTURE = REPO / 'tests/fixtures/surface_spop'


def _mesh(xyz, radii, spacing):
    return solvent_accessible_mesh(np.asarray(xyz, dtype=float), np.asarray(radii, dtype=float),
                                   spacing, 64 * 2**20, progress=False)


@pytest.mark.parametrize('separation', [None, 3.3])
def test_sphere_areas_converge_to_analytic_and_sampled_reference(separation):
    probe = 1.4
    radius = ATOMIC_RADII['C'] + probe
    xyz = [[0, 0, 0]] if separation is None else [[0, 0, 0], [separation, 0, 0]]
    analytic = 4 * np.pi * radius**2 if separation is None else 4 * np.pi * radius * (radius + separation / 2)
    coarse, _ = _mesh(xyz, [radius] * len(xyz), 0.5)
    fine, _ = _mesh(xyz, [radius] * len(xyz), 0.2)
    assert abs(fine.area - analytic) < abs(coarse.area - analytic)
    assert fine.area == pytest.approx(analytic, rel=0.005)
    assert fine.n_open_edges == 0
    # VTK normals on an isolated sphere should point away from the atomic center.
    if separation is None:
        assert np.all(np.einsum('ij,ij->i', fine.point_normals, fine.points) > 0)
        corners = fine.points[fine.regular_faces]
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        assert np.all(np.einsum('ij,ij->i', corners.mean(axis=1), normals) > 0)

    model = Model.Model(0)
    chain = Chain.Chain('A')
    model.add(chain)
    for number, point in enumerate(xyz, 1):
        residue = Residue.Residue((' ', number, ' '), 'ALA', '')
        chain.add(residue)
        residue.add(Atom.Atom('CA', np.array(point, dtype=float), 90, 1, ' ', ' CA ', number, element='C'))
    ShrakeRupley(probe_radius=probe, n_points=1920).compute(model, level='M')
    assert model.sasa == pytest.approx(analytic, rel=0.006)
    assert fine.area == pytest.approx(model.sasa, rel=0.006)


def test_mesh_retains_sealed_solvent_accessible_boundary():
    xyz = np.concatenate([np.eye(3), -np.eye(3)]) * 3.6
    mesh, _ = _mesh(xyz, [3.1] * len(xyz), 0.2)
    components = mesh.connectivity()
    assert set(components.cell_data['RegionId']) == {0, 1}
    assert mesh.n_open_edges == 0


def test_grid_budget_fails_before_allocation(monkeypatch):
    def forbidden(*_args, **_kwargs):
        pytest.fail('Dense field was allocated before the memory limit was checked.')

    monkeypatch.setattr('src.surface_geometry.np.full', forbidden)
    with pytest.raises(MemoryError, match='above the'):
        solvent_accessible_mesh(np.zeros((1, 3)), np.array([3.1]), 0.001, 2**20, progress=False)


def test_vertex_mapping_uses_radii_and_flags_stable_ties():
    xyz = np.array([[0, 0, 0], [3, 0, 0], [3, 0, 0]], dtype=float)
    radii = np.array([2.0, 3.7, 3.7])
    atoms = SurfaceAtoms(xyz, radii, np.array([4, 9, 10]), ('CA', 'CA', 'CA'), ('C', 'C', 'C'), 'A')
    points = np.array([[0.2, 0, 0], [-0.7, 0, 0]])
    # The smaller atom has the minimum signed distance at both points.
    measured = vertex_ownership(points, atoms, radii, 1.0, 0.05, progress=False)
    np.testing.assert_array_equal(measured['atom_id'], [0, 0])
    np.testing.assert_array_equal(measured['canonical_residue'], [4, 4])
    np.testing.assert_array_equal(measured['atom_candidate_count'], [1, 1])
    # A point near the smaller center can belong to the larger spheres.
    points = np.array([[1.3, 0.1, 0]])
    a = vertex_ownership(points, atoms, radii, 1.0, 0.05, progress=False)
    b = vertex_ownership(points, atoms, radii, 1.0, 0.05, progress=False)
    np.testing.assert_array_equal(a['atom_id'], [1])
    np.testing.assert_array_equal(a['canonical_residue'], [9])
    np.testing.assert_array_equal(a['atom_candidate_count'], [2])
    np.testing.assert_array_equal(a['ambiguous_residue'], [True])
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])


@pytest.mark.parametrize(('mutation', 'message'), [
    ('wrong_accession', 'primary accession'), ('fragment', 'full-length'),
    ('wrong_version', 'versioned full-length'), ('wrong_sequence', 'full-length'),
    ('wrong_pdb_date', 'creation date'), ('missing_residue', 'sequence/numbering'),
    ('duplicate_atom', 'duplicate or unparsed'),
])
def test_rejects_unverifiable_input_even_before_using_its_provenance(tmp_path, mutation, message):
    source = tmp_path / 'source'
    copytree(FIXTURE, source)
    uni, af, pdb = [source / name for name in input_names('O43791')]
    if mutation == 'wrong_accession':
        value = json.loads(uni.read_text(encoding='utf-8'))
        value['primaryAccession'] = 'Q965N3'
        write_json(uni, value)
    elif mutation in ('fragment', 'wrong_version', 'wrong_sequence'):
        value = json.loads(af.read_text(encoding='utf-8'))
        record = value[0]
        if mutation == 'fragment':
            record['uniprotEnd'] -= 1
        elif mutation == 'wrong_version':
            record['latestVersion'] += 1
        else:
            record['sequence'] = 'W' + record['sequence'][1:]
        write_json(af, value)
    else:
        lines = pdb.read_text(encoding='ascii').splitlines()
        if mutation == 'wrong_pdb_date':
            lines[0] = lines[0][:50] + '01-JAN-23' + lines[0][59:]
        elif mutation == 'missing_residue':
            lines = [line for line in lines if not (line.startswith('ATOM') and line[22:26].strip() == '10')]
        else:
            first = next(i for i, line in enumerate(lines) if line.startswith('ATOM'))
            lines.insert(first, lines[first])
        pdb.write_text('\n'.join(lines) + '\n', encoding='ascii')
    with pytest.raises(ValueError, match=message):
        validate_model(source, 'O43791')


def test_versioned_download_and_input_tampering(tmp_path, monkeypatch):
    uni, af, pdb = input_names('O43791')
    responses = {
        'https://rest.uniprot.org/uniprotkb/O43791.json': uni,
        'https://alphafold.ebi.ac.uk/api/prediction/O43791': af,
        'https://alphafold.ebi.ac.uk/files/AF-O43791-F1-model_v6.pdb': pdb,
    }
    urls = []

    def reply(url, timeout):
        urls.append(url)
        stream = BytesIO((FIXTURE / responses[url]).read_bytes())
        stream.geturl = lambda: url
        return stream

    monkeypatch.setattr('src.surface_inputs.urlopen', reply)
    root = tmp_path / 'online'
    settings = SurfaceSettings('o43791')
    run = SurfaceRun(root, settings, progress=False)
    _, proof = run.inputs()
    assert urls == list(responses)
    assert proof['source']['kind'] == 'versioned_database_download'
    assert SurfaceRun(root, settings, progress=False).inputs(offline=True)[1] == proof
    assert len(urls) == 3
    (root / 'inputs' / pdb).write_bytes(b'tampered')
    with pytest.raises(ValueError, match='checksum'):
        SurfaceRun(root, settings, progress=False).inputs(offline=True)


def test_unverified_sources_nested_outputs_and_changed_settings_are_blocked(tmp_path):
    with pytest.raises(ValueError, match='canonical UniProt'):
        SurfaceSettings('O43791-2')
    root = tmp_path / 'legacy'
    root.mkdir()
    (root / 'config.json').write_text('{}', encoding='utf-8')
    settings = SurfaceSettings('O43791')
    with pytest.raises(ValueError, match='dedicated surface output'):
        SurfaceRun(root / 'new', settings)
    output = tmp_path / 'surface'
    run = SurfaceRun(output, settings)
    with pytest.raises(FileNotFoundError, match='Offline mode'):
        run.inputs(offline=True)
    with pytest.raises(ValueError, match='checksums record'):
        run.inputs(root, offline=True)
    with pytest.raises(ValueError, match='different frozen settings'):
        SurfaceRun(output, SurfaceSettings('O43791', grid_spacing_A=0.25))


def test_nonhuman_input_from_correspondence_checksums(tmp_path, monkeypatch):
    source = tmp_path / 'previous_run'
    # These frozen fixture bytes match the original PNPT1 archive manifest.
    files = {'structures/Q965N3.pdb': '6cb4e25fc82837c75e3fa2232952a53a083b14259351e898945516ea8ed704f9',
             'structures/Q965N3_alphafold.json': '1b9a70eada916f0527f71139b422ca6424810069a1716ea653022a5ad6c3951b',
             'structures/Q965N3_uniprot.json': 'fddffbc3dd71151498187fdcee6d4b04be8e75c57bffa5f5407b9954930521dc'}
    (source / 'structures').mkdir(parents=True)
    (source / 'analysis').mkdir()
    for name in files:
        copyfile(REPO / 'tests/fixtures' / name, source / name)
    methodology = source / 'analysis/methodology.json'
    write_json(methodology, dict(input_sha256=files))
    run = SurfaceRun(tmp_path / 'test_surface', SurfaceSettings('Q965N3'), progress=False)
    # Produce the exact Milestone 1 checkpoint fingerprint for these baseline bytes.
    run.geometry_source['surface_workflow.py'] = _LEGACY_WORKFLOW_HASHES[0]
    _, provenance = run.inputs(source, offline=True)
    assert provenance['source']['kind'] == 'correspondence_run'
    assert provenance['model']['organism'] == 'Caenorhabditis elegans'
    assert provenance['model']['length'] == 738
    table, reference = run.exposure()
    mesh, report = run.surface()
    assert len(table) == 738
    assert report['passed']
    assert report['mesh_area_A2'] == pytest.approx(reference['higher_sampling_total_A2'], rel=0.05)
    assert np.unique(mesh.point_data['canonical_residue']).size > 500
    assert run.export().is_file()
    table_base = pd.read_csv(run.root / 'residues/residues.csv')
    pd.testing.assert_frame_equal(table[table_base.columns], table_base, check_exact=True)
    mesh_base = pv.read(run.root / 'surface/surface.vtp')
    np.testing.assert_array_equal(mesh.faces, mesh_base.faces)
    np.testing.assert_array_equal(mesh.points, mesh_base.points)
    for field in mesh_base.point_data:
        np.testing.assert_array_equal(mesh.point_data[field], mesh_base.point_data[field])
    np.testing.assert_array_equal(mesh['kyte_doolittle_hydropathy'],
                                  table.set_index('canonical_residue').loc[mesh['canonical_residue'],
                                                                            'kyte_doolittle_hydropathy'])

    def forbidden(*args, **kwargs):
        pytest.fail('Chemistry replay attempted to regenerate existing science.')

    for step in ('residue_exposure', 'solvent_accessible_mesh', 'vertex_ownership'):
        monkeypatch.setattr(f'src.surface_workflow.{step}', forbidden)
    previous = run.residue_export, run.mesh_export, run.export()
    hashes = [digest(file) for file in previous]
    replay = SurfaceRun(run.root, run.settings, progress=False)
    replay.inputs(offline=True)
    replay.exposure()
    replay.surface()
    assert (replay.residue_export, replay.mesh_export, replay.export()) == previous
    replay.chemistry_source['source_sha256'] = 'changed-in-test'
    replay.exposure()
    replay.surface()
    assert all(new != old for new, old in zip((replay.residue_export, replay.mesh_export, replay.export()), previous))
    assert [digest(file) for file in previous] == hashes
    assert all(digest(source / name) == checksum for name, checksum in files.items())
    assert digest(methodology) == provenance['source']['proof_sha256']


def test_spop_fresh_notebook_and_unchanged_offline_replay(tmp_path):
    root = tmp_path / 'notebook_run'

    def execute(source):
        notebook = nbformat.read(REPO / 'protein_surface_analysis.ipynb', as_version=4)
        nbformat.validate(notebook)
        parameters = next(cell for cell in notebook.cells if cell.id == 'parameters')
        settings = parameters.source.replace('RUN_DIRECTORY = None', f'RUN_DIRECTORY = Path({str(root)!r})')
        settings = settings.replace('INPUT_SOURCE = None', f'INPUT_SOURCE = {source!r}')
        settings = settings.replace('OFFLINE = False', 'OFFLINE = True').replace('SHOW_PROGRESS = True', 'SHOW_PROGRESS = False')
        parameters.source = (f'import sys\nfrom pathlib import Path\n'
                             f'assert Path(sys.executable).resolve() == Path({sys.executable!r}).resolve()\n' + settings)
        NotebookClient(notebook, timeout=90, kernel_name='python3', resources={'metadata': {'path': str(REPO)}}).execute()

    execute(str(FIXTURE))
    report_file, = root.glob('report-*/manifest.json')
    before = digest(report_file)
    manifest = json.loads(report_file.read_text(encoding='utf-8'))
    assert manifest['model']['gene'] == 'SPOP'
    assert manifest['model']['organism'] == 'Homo sapiens'
    assert manifest['model']['length'] == 374
    assert manifest['validation']['passed']
    assert manifest['validation']['low_confidence_residues'] == 42
    annotated = pv.read(root / manifest['annotated_vtp'])
    original = pv.read(root / 'surface/surface.vtp')
    np.testing.assert_array_equal(annotated.faces, original.faces)
    np.testing.assert_array_equal(annotated.points, original.points)
    for field in original.point_data:
        np.testing.assert_array_equal(annotated.point_data[field], original.point_data[field])
    execute(None)
    assert digest(report_file) == before
    assert all(digest(root / name) == checksum for name, checksum in manifest['artifact_sha256'].items())
    with (root / 'residues/residues.csv').open('a', encoding='utf-8') as stream:
        stream.write('corrupt\n')
    run = SurfaceRun(root, SurfaceSettings('O43791'), progress=False)
    run.inputs(offline=True)
    with pytest.raises(ValueError, match='checksum-mismatched surface artifact'):
        run.exposure()
