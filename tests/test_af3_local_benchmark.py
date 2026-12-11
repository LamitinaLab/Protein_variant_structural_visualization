"""Opt-in PDHA1–PDHB integration tests using the user's ignored Server ZIP."""

from hashlib import sha256
import ast
from io import StringIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from nbclient import NotebookClient
import nbformat
import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import cdist

from src.complex_contacts import ComplexContacts
from src.complex_plots import pae_color_max, pae_plot_directions, plot_pae
from src.complex_viewer import ComplexViewer
from src.complex_workflow import analyze_complex, export_complex


REPO = Path(__file__).resolve().parents[1]
BENCHMARK = 'inputs/AlphaFold3/fold_2026_12_10_17_22_pdha1_pdhb_v2.zip'
CONFIG = {'chain_names': {'A': 'PDHA1', 'B': 'PDHB'}, 'expected_accessions': {'A': 'P08559', 'B': 'P11177'}}


@pytest.fixture
def local_data():
    root = os.environ.get('AF3_BENCHMARK_ROOT')
    if not root:
        pytest.skip('Set AF3_BENCHMARK_ROOT to the primary checkout for private AF3 validation.')
    root = Path(root).resolve()
    path = root / BENCHMARK
    assert path.is_file(), f'Corrected local AlphaFold Server ZIP is missing: {path}'
    references = {'P08559': root / 'archive/PDHA1_R378/structures/P08559_uniprot.json',
                  'P11177': root / 'archive/PDHA1_R378_legacy/structures/interface_references/P11177_uniprot.json'}
    return path, references


def test_actual_benchmark_zip_and_directory_match_independent_confidence_reads(local_data, tmp_path):
    path, references = local_data
    archive_hash = sha256(path.read_bytes()).hexdigest()
    data = analyze_complex(path, uniprot_records=references, progress=False, **CONFIG)
    assert data.validation['archive_sha256'] == archive_hash
    assert len(data.models) == 5
    assert data.model_summary.server_rank_index.tolist() == list(range(5))
    assert data.chain_summary.canonical_verified.all()
    assert data.chain_summary.groupby('label_chain').submitted_length.first().to_dict() == {'A': 390, 'B': 359}
    assert (data.chain_summary.observed_residues == data.chain_summary.submitted_length).all()
    assert len(data.token_mapping) == 5 * 749
    for chain, position, aa in [('A', 378, 'R'), ('B', 311, 'E')]:
        rows = data.token_mapping.query('label_chain == @chain and canonical_position == @position')
        assert len(rows) == 5 and (rows.amino_acid == aa).all() and rows.observed.all()
        expected_token = (390 if chain == 'B' else 0) + position - 1
        assert (rows.token_index == expected_token).all()

    extracted = tmp_path / 'extracted'
    with ZipFile(path) as archive:
        for model in data.models:
            raw = json.loads(archive.read(model.files.full_data))
            summary = json.loads(archive.read(model.files.summary_confidences))
            assert summary['iptm'] == 0.83 and summary['ptm'] == 0.87
            assert model.confidence.summary == summary
            assert model.confidence.pae.shape == (749, 749)
            assert not np.array_equal(model.confidence.pae, model.confidence.pae.T)
            np.testing.assert_array_equal(model.confidence.pae, raw['pae'])
            np.testing.assert_array_equal(model.confidence.contact_probs, raw['contact_probs'])
            np.testing.assert_array_equal(model.confidence.atom_plddts, raw['atom_plddts'])
            assert model.confidence.token_ids == tuple(zip(raw['token_chain_ids'], raw['token_res_ids']))
            assert len(model.structure.atoms) == 5785
        # Use only member paths already checked by the importer.
        for record in data.inventory:
            name = record['path']
            target = extracted / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(name) as source, target.open('xb') as destination:
                shutil.copyfileobj(source, destination)
    directory = analyze_complex(extracted, uniprot_records=references, progress=False, **CONFIG)
    assert directory.inventory == data.inventory
    assert directory.validation['member_inventory_sha256'] == data.validation['member_inventory_sha256']
    for field in ('model_summary', 'chain_summary', 'token_mapping'):
        pd.testing.assert_frame_equal(getattr(directory, field), getattr(data, field), check_exact=True)
    for archived, unpacked in zip(data.models, directory.models, strict=True):
        assert archived.structure == unpacked.structure
        np.testing.assert_array_equal(archived.confidence.pae, unpacked.confidence.pae)
        np.testing.assert_array_equal(archived.confidence.contact_probs, unpacked.confidence.contact_probs)
        np.testing.assert_array_equal(archived.confidence.atom_plddts, unpacked.confidence.atom_plddts)
    output = export_complex(data, 'actual', tmp_path / 'runs')
    assert (output / 'terms_of_use.md').read_bytes() == data.terms
    assert export_complex(data, 'actual', tmp_path / 'runs') == output
    assert sha256(path.read_bytes()).hexdigest() == archive_hash


def test_actual_benchmark_notebook_from_fresh_kernel(local_data, tmp_path):
    path, references = local_data
    notebook = nbformat.read(REPO / 'protein_complex_analysis.ipynb', as_version=4)
    nbformat.validate(notebook)
    config = next(cell for cell in notebook.cells if cell.id == 'configuration')
    launch = [node.value for node in ast.parse(config.source).body
              if isinstance(node, ast.Assign)
              and any(isinstance(target, ast.Name) and target.id == 'LAUNCH_INTERACTIVE_VIEWER'
                      for target in node.targets)]
    assert len(launch) == 1 and ast.literal_eval(launch[0]) is False
    primary = REPO
    if (REPO / '.git').is_file():
        primary = Path(subprocess.check_output(['git', 'rev-parse', '--path-format=absolute', '--git-common-dir'],
                                               cwd=REPO, text=True).strip()).parent.resolve()
    # Execute the normal discovery configuration when the benchmark is in the primary checkout.
    if path.parents[2] != primary:
        config.source += (f'\nINPUT_PATH = Path({str(path)!r})\n'
                          f'UNIPROT_RECORDS = { {k: str(v) for k, v in references.items()}!r}')
    config.source += (f'\nimport sys\nassert Path(sys.executable).resolve() == Path({sys.executable!r}).resolve()\n'
                      f'RUN_ID = "fresh_kernel"\nRUNS_ROOT = Path({str(tmp_path)!r})')
    executed = NotebookClient(notebook, timeout=120, kernel_name='python3',
                              resources={'metadata': {'path': str(REPO)}}).execute()
    manifest = json.loads((tmp_path / 'fresh_kernel/manifest.json').read_text())
    assert (tmp_path / 'fresh_kernel/token_mapping.csv').is_file()
    assert 'terms_of_use.md' in manifest['sha256']
    assert manifest['milestone_2']['model_rank'] == 0
    assert manifest['milestone_2']['input_archive_sha256'] == sha256(path.read_bytes()).hexdigest()
    assert all(value['canonical_verified'] for value in manifest['milestone_2']['reference_and_display_settings'].values())
    assert 'complex_target.png' in manifest['sha256']
    assert len([name for name in manifest['sha256'] if name.startswith('pae_')]) == 6
    pae = next(cell for cell in executed.cells if cell.id == 'pae')
    assert sum('image/png' in output.get('data', {}) for output in pae.outputs) == 3


def _independent_atoms(archive, model):
    # Read atom-site columns directly, independently of the project's records.
    cif = MMCIF2Dict(StringIO(archive.read(model.files.model).decode('utf-8-sig')))
    block = {field: np.array(cif[f'_atom_site.{field}']) for field in (
        'id', 'label_asym_id', 'label_seq_id', 'label_atom_id', 'type_symbol', 'B_iso_or_equiv')}
    points = np.column_stack([cif[f'_atom_site.Cartn_{axis}'] for axis in 'xyz']).astype(float)
    heavy = ~np.isin(block['type_symbol'], ['H', 'D', 'T'])
    block['points'] = points
    return {chain: {key: values[heavy & (block['label_asym_id'] == chain)] for key, values in block.items()}
            for chain in ['A', 'B']}


def test_actual_milestone2_contacts_figures_and_viewer_agree_with_source(local_data):
    path, references = local_data
    original_hash = sha256(path.read_bytes()).hexdigest()
    data = analyze_complex(path, uniprot_records=references, progress=False, **CONFIG)
    contacts = ComplexContacts(data)
    viewer = ComplexViewer(contacts, 0, color_mode='interface', contact_lines='selected', resolution=(640, 480))
    try:
        viewer.build(off_screen=True)
        viewer.select_residue(('A', 378))
        with ZipFile(path) as archive:
            for rank, model in contacts.models.items():
                raw = json.loads(archive.read(model.files.full_data))
                pae = np.asarray(raw['pae'])
                token_chains = np.array(raw['token_chain_ids'])
                for _, direction in pae_plot_directions(('A', 'B')):
                    expected = pae if direction is None else pae[np.ix_(token_chains == direction[0],
                                                                        token_chains == direction[1])]
                    image = plot_pae(model, contacts.names, direction=direction, vmax=pae_color_max(data)).axes[0].images[0]
                    np.testing.assert_array_equal(image.get_array(), expected)
                atoms = _independent_atoms(archive, model)
                a, b = atoms['A'], atoms['B']
                independent = {}
                for start in range(0, len(a['id']), 256):
                    distances = cdist(a['points'][start:start + 256], b['points'])
                    for i, j in zip(*np.nonzero(distances <= 5), strict=True):
                        key = int(a['label_seq_id'][i + start]), int(b['label_seq_id'][j])
                        independent[key] = min(independent.get(key, np.inf), distances[i, j])
                observed = {(pair.atom_a.residue.label_seq_id, pair.atom_b.residue.label_seq_id): pair.distance_A
                            for pair in contacts.result(rank).pairs}
                assert observed == pytest.approx(independent, abs=1e-12)
                count_a, count_b = (len({r[i] for r in independent}) for i in range(2))
                summary = contacts.summary().set_index('server_rank_index').loc[rank]
                assert (summary['interface_residues[A]'], summary['interface_residues[B]'],
                        summary['contacting_residue_pairs']) == (count_a, count_b, len(independent))

                ai = np.flatnonzero(a['label_seq_id'] == '378')
                bi = np.flatnonzero(b['label_seq_id'] == '311')
                distances = cdist(a['points'][ai], b['points'][bi])
                r, c = np.unravel_index(np.argmin(distances), distances.shape)
                ai_ca = ai[a['label_atom_id'][ai] == 'CA'][0]
                bi_ca = bi[b['label_atom_id'][bi] == 'CA'][0]
                i, j = ('A', 378), ('B', 311)
                token_lookup = {key: token for token, key in enumerate(zip(raw['token_chain_ids'], raw['token_res_ids'],
                                                                           strict=True))}
                pa, pb = token_lookup[i], token_lookup[j]
                minimum = distances[r, c]
                plddt_a, plddt_b = float(a['B_iso_or_equiv'][ai_ca]), float(b['B_iso_or_equiv'][bi_ca])
                target = contacts.table(rank, i).query('b_label_chain == "B" and b_label_seq_id == 311')
                assert (not target.empty) == (minimum <= 5)
                if not target.empty:
                    row = target.iloc[0]
                    assert (row.a_atom_id, row.b_atom_id) == (a['id'][ai[r]], b['id'][bi[c]])
                    assert row.distance_A == pytest.approx(minimum, abs=1e-12)
                    assert (row.a_ca_plddt, row.b_ca_plddt) == (plddt_a, plddt_b)
                    assert (row.pae_align_a_score_b_A, row.pae_align_b_score_a_A) == (pae[pa, pb], pae[pb, pa])

                viewer.set_model(rank)
                assert viewer.selection == i and set(viewer.chain_meshes) == {'A', 'B'}
                for chain, source in atoms.items():
                    mesh = viewer.chain_meshes[chain]
                    model_points = [atom.coordinates for atom in model.structure.atoms
                                    if atom.residue.label_chain == chain and atom.element not in {'H', 'D', 'T'}]
                    np.testing.assert_array_equal(model_points, source['points'])
                    ca_conf = {int(label): float(score) for label, score, name in
                               zip(source['label_seq_id'], source['B_iso_or_equiv'], source['label_atom_id'], strict=True)
                               if name == 'CA'}
                    ids = mesh.cell_data['label_seq_id']
                    np.testing.assert_array_equal(mesh.cell_data['cif_plddt'], [ca_conf[key] for key in ids])
                selected_lines = contacts.result(rank).involving(i)
                if selected_lines:
                    assert viewer.contact_mesh.n_lines == len(selected_lines)
                    xyz_by_id = {str(atom_id): xyz for source in atoms.values()
                                 for atom_id, xyz in zip(source['id'], source['points'], strict=True)}
                    np.testing.assert_array_equal(viewer.contact_mesh.points, [xyz_by_id[atom.atom_id]
                                                  for pair in selected_lines for atom in (pair.atom_a, pair.atom_b)])
                else:
                    assert viewer.contact_mesh is None
                rgb = viewer.plotter.screenshot()
                assert rgb.shape == (480, 640, 3) and np.ptp(rgb, axis=(0, 1)).max() > 30
    finally:
        viewer.close()
    assert sha256(path.read_bytes()).hexdigest() == original_hash


def test_actual_trame_launch_and_cleanup(local_data):
    if os.environ.get('AF3_TRAME_SMOKE') != '1':
        pytest.skip('Set AF3_TRAME_SMOKE=1 on a host that supports a local Trame server.')
    path, _ = local_data
    notebook = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(f'''
from src.complex_contacts import ComplexContacts
from src.complex_viewer import ComplexViewer
from src.complex_workflow import analyze_complex
analysis = analyze_complex({str(path)!r}, progress=False)
viewer = ComplexViewer(ComplexContacts(analysis), 0, resolution=(480, 360), height=480)
try:
    viewer.launch('trame')
    assert viewer.backend == 'trame' and viewer.widget is not None
    assert '100%' in viewer.widget.value and '480px' in viewer.widget.value
    viewer.select_residue(('A', 378))
    assert '3.281' in viewer._inspection_widget.value
    assert '93.82 / 98.18' in viewer._inspection_widget.value
    assert '2.6 / 3.1' in viewer._inspection_widget.value
    assert 'ipTM 0.83' in viewer._confidence_widget.value
    viewer.panel.children[0].children[0].value = 4
    viewer.panel.children[0].children[1].value = 'plddt'
    viewer.select_residue(('A', 378))
    viewer.set_contact_lines('selected')
    viewer.close_up()
    assert viewer.rank == 4 and viewer.color_mode == 'plddt' and viewer.contact_mesh.n_lines > 0
    assert '2.396' in viewer._inspection_widget.value
    assert 'Server rank 4' in viewer._confidence_widget.value
    viewer.set_threshold(1.0)
    assert viewer.contact_mesh is None and 'No geometric contacts' in viewer._inspection_widget.value
    html = viewer.plotter.trame.export_html(None)
    assert len(html.getvalue()) > 1000
    print('Trame initialized, rank/color callbacks rendered, standalone scene serialized')
finally:
    viewer.close()
assert viewer.widget is None and viewer.plotter is None
''')])
    executed = NotebookClient(notebook, timeout=90, kernel_name='python3',
                              resources={'metadata': {'path': str(REPO)}}).execute()
    assert any('standalone scene serialized' in output.get('text', '') for output in executed.cells[0].outputs)
