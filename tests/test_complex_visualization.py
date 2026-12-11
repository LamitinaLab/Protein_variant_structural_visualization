"""Synthetic regression coverage for AlphaFold Server complex geometry and rendering."""

from dataclasses import replace
from hashlib import sha256
import json

import numpy as np
from PIL import Image
import pyvista as pv
import pytest

from src import complex_export
from src.complex_contacts import ComplexContacts, find_contacts
from src.complex_export import export_complex_run
from src.complex_plots import pae_block, pae_color_max, plot_pae
from src.complex_structure import Atom, ComplexStructure, Residue
from src.complex_geometry import ELEMENT_COLORS, stick_mesh
from src.complex_viewer import ComplexRenderSettings, ComplexViewer, PLDDT_COLORS, _dashed_segments, plddt_rgb
from src.complex_workflow import analyze_complex
from test_complex_analysis import _bundle


@pytest.fixture
def study(tmp_path):
    path = _bundle(tmp_path / 'data')
    return ComplexContacts(analyze_complex(path, chain_names={'A': 'First', 'B': 'Second'}, progress=False))


def test_contacts_use_heavy_atom_minima_and_chain_instance_keys():
    residues = {(chain, label): Residue(chain, '1', label, aa, position)
                for chain in ('A', 'B', 'C') for position, (label, aa) in enumerate([(10, 'A'), (30, 'G')], 1)}
    specs = [('A', 10, 'CA', 'C', (0., 0., 0.)), ('A', 10, 'CB', 'C', (0., 1., 0.)),
             ('A', 10, 'H', 'H', (0., 0., 4.)), ('A', 30, 'D', 'D', (0., 0., 4.)),
             ('A', 30, 'CA', 'C', (-25., 0., 0.)), ('B', 10, 'CA', 'C', (0., 0., 5.)),
             ('B', 10, 'CB', 'C', (0., 1., 5.)), ('B', 30, 'CA', 'C', (15., 0., 0.)),
             ('C', 10, 'CA', 'C', (0., 0., 9.)), ('C', 30, 'CA', 'C', (16., 0., 0.))]
    atoms = tuple(Atom(str(i), residues[chain, label], name, name, element, point, 80.)
                  for i, (chain, label, name, element, point) in enumerate(specs))
    structure = ComplexStructure(dict.fromkeys(('A', 'B', 'C'), 'AG'), residues, atoms, {})
    contacts = find_contacts(structure)
    assert contacts.residues_by_chain == {'A': {('A', 10)}, 'B': {('B', 10), ('B', 30)},
                                         'C': {('C', 10), ('C', 30)}}
    ab, bc, bc30 = contacts.pairs
    assert (ab.distance_A, ab.atom_a, ab.atom_b) == (5.0, atoms[0], atoms[5])
    assert (bc.distance_A, bc.atom_a, bc.atom_b) == (4.0, atoms[5], atoms[8])
    assert (bc30.distance_A, bc30.atom_a, bc30.atom_b) == (1.0, atoms[7], atoms[9])
    assert contacts.involving(('B', 10))[1].atom_b == atoms[0]
    assert find_contacts(structure, np.nextafter(5., 0.)).pairs == (bc, bc30)
    with pytest.raises(ValueError, match='finite, positive'):
        find_contacts(structure, np.nan)


def test_threshold_refreshes_only_derived_contacts(study):
    model = study.model(0)
    original = study.result(0)
    study.set_threshold(5)
    assert study.result(0) is original
    study.set_threshold(0.5)
    assert not study.result(0).pairs
    assert study.model(0) is model
    assert model.confidence.pae[0, 1] == 5
    assert model.structure.atoms[0].coordinates == (1., 0., 0.)
    assert study.table(0, ('A', 10)).empty
    with pytest.raises(ValueError, match='Unknown target'):
        study.table(0, ('B', 10))


def test_asymmetric_pae_axes_boundaries_and_token_labels(study):
    model = study.model(0)
    original = model.confidence.pae.copy()
    np.testing.assert_array_equal(pae_block(model.confidence, 'A', 'B').values, [[2], [3]])
    np.testing.assert_array_equal(pae_block(model.confidence, 'B', 'A').values, [[5, 7]])
    vmax = pae_color_max(study.analysis)
    full = plot_pae(model, study.names, vmax=vmax).axes[0]
    np.testing.assert_array_equal(full.images[0].get_array(), original)
    assert full.images[0].get_interpolation() == 'none'
    assert full.images[0].get_rasterized()
    assert full.images[0].origin == 'upper'
    assert full.lines[0].get_ydata() == [0.5, 0.5]
    assert full.lines[1].get_xdata() == [0.5, 0.5]
    assert [tick.get_text() for tick in full.get_xticklabels()] == ['Second (B)', 'First (A)']
    directed = plot_pae(model, study.names, vmax=vmax, direction=('A', 'B')).axes[0]
    assert directed.images[0].get_clim() == full.images[0].get_clim() == (0, 7)
    assert 'Scored residue · Second (B)' in directed.get_xlabel()
    assert 'Alignment reference · First (A)' in directed.get_ylabel()
    assert [tick.get_text() for tick in directed.get_yticklabels()] == ['10', '30']
    assert [tick.get_text() for tick in directed.get_xticklabels()] == ['4']
    np.testing.assert_array_equal(model.confidence.pae, original)


def test_plddt_categories_at_boundaries():
    expected = [pv.Color(PLDDT_COLORS[i]).int_rgb for i in [0, 0, 1, 1, 2, 2, 3, 3]]
    np.testing.assert_array_equal(plddt_rgb([0, 49.99, 50, 69.99, 70, 89.99, 90, 100]), expected)
    with pytest.raises(ValueError, match='finite scores'):
        plddt_rgb([101])


def test_element_colors_and_dashed_contact_endpoints(study):
    original = study.model(0).structure.atoms[0]
    atoms = (original, replace(original, name='N', element='N', coordinates=(1., 1., 0.)),
             replace(original, name='O', element='O', coordinates=(1., 0., 1.)))
    mesh = stick_mesh(atoms, carbon_color='#AA235F', atom_radius=0.26, stick_radius=0.15)
    colors = set(map(tuple, mesh.cell_data['display_rgb']))
    assert colors == {pv.Color(c).int_rgb for c in ('#AA235F', ELEMENT_COLORS['N'], ELEMENT_COLORS['O'])}
    points = np.array([[1., 0., 0.], [1., 0., 3.281]])
    dashed = _dashed_segments(points)
    np.testing.assert_array_equal(dashed.points[[0, -1]], points)
    assert dashed.n_lines > 1
    assert np.all(dashed.points[2::2, 2] > dashed.points[1:-1:2, 2])
    with pytest.raises(ValueError, match='finite and positive'):
        ComplexRenderSettings(contact_line_width=0)


def test_live_widgets_follow_model_residue_and_cutoff(study):
    pytest.importorskip('ipywidgets')
    base = study.model(0)
    atoms = tuple(replace(atom, coordinates=(4., 0., 0.))
                  if atom.residue.label_chain == 'B' else atom for atom in base.structure.atoms)
    confidence = replace(base.confidence, summary=base.confidence.summary | {'ptm': 0.92, 'has_clash': True})
    second = replace(base, files=replace(base.files, rank=1), structure=replace(base.structure, atoms=atoms),
                     confidence=confidence)
    study = ComplexContacts(replace(study.analysis, models=(base, second)))
    viewer = ComplexViewer(study, 0, contact_lines='selected', resolution=(440, 320)).build(off_screen=True)
    try:
        viewer._notebook_controls()
        assert 'Select or right-click' in viewer._inspection_widget.value
        viewer.select_residue(('A', 10))
        assert 'First A1' in viewer._inspection_widget.value and 'Second E1' in viewer._inspection_widget.value
        assert '2.000' in viewer._inspection_widget.value
        viewer.set_model(1)
        assert '3.000' in viewer._inspection_widget.value
        assert 'pTM 0.92' in viewer._confidence_widget.value and 'Server clash flag yes' in viewer._confidence_widget.value
        viewer.select_residue(('A', 30))
        assert 'First G2' in viewer._inspection_widget.value and '2.000' in viewer._inspection_widget.value
        viewer.close_up()
        viewer.set_close_up_opacity(0.4)
        assert viewer.chain_actors['A'].prop.opacity == pytest.approx(0.4)
        viewer.full_view()
        assert viewer.chain_actors['A'].prop.opacity == 1
        viewer.set_threshold(1.0)
        assert 'No geometric contacts' in viewer._inspection_widget.value
        assert '0 pairs' in viewer._confidence_widget.value and viewer.contact_mesh is None
    finally:
        viewer.close()


def test_scene_updates_model_coloring_visibility_and_picking(study):
    base = study.model(0)
    atoms = tuple(replace(atom, coordinates=(atom.coordinates[0], 5., 2.), cif_plddt=96.)
                  for atom in base.structure.atoms)
    one = replace(base, files=replace(base.files, rank=1), structure=replace(base.structure, atoms=atoms))
    study = ComplexContacts(replace(study.analysis, models=(base, one)), 1.5)
    viewer = ComplexViewer(study, 0, resolution=(440, 320)).build(off_screen=True)
    try:
        mesh = viewer.chain_meshes['A']
        canvas = viewer.plotter.screenshot()
        camera = viewer.plotter.camera_position
        scale = viewer.plotter.camera.parallel_scale
        viewer.set_coloring('plddt')
        np.testing.assert_array_equal(mesh.cell_data['display_rgb'], plddt_rgb(mesh.cell_data['cif_plddt']))
        assert np.any(viewer.plotter.screenshot() != canvas)
        viewer.set_coloring('interface')
        interface = mesh.cell_data['label_seq_id'] == 30
        np.testing.assert_array_equal(mesh.cell_data['display_rgb'][interface][0], viewer.colors['A'].int_rgb)
        assert not np.array_equal(mesh.cell_data['display_rgb'][~interface][0], viewer.colors['A'].int_rgb)

        viewer.set_contact_lines('selected')
        viewer.select_residue(('A', 30))
        assert set(viewer.highlight_actors) == {('A', 30), ('B', 4)}
        np.testing.assert_array_equal(viewer.contact_mesh.points, [[2, 0, 0], [3, 0, 0]])
        viewer.set_visibility('B', False)
        assert not viewer.chain_actors['B'].visibility
        assert viewer.contact_mesh is None
        assert set(viewer.highlight_actors) == {('A', 30)}
        viewer.set_opacity('A', 0.58)
        assert viewer.chain_actors['A'].prop.opacity == pytest.approx(0.58)
        assert viewer.plotter.camera_position == camera
        assert viewer.plotter.camera.parallel_scale == scale

        viewer.set_model(1)
        assert viewer.selection == ('A', 30)
        assert viewer.chain_meshes['A'].bounds[2] > mesh.bounds[3]
        np.testing.assert_array_equal(viewer.chain_meshes['A']['cif_plddt'], 96.)
        assert not viewer.chain_actors['B'].visibility
        viewer.set_visibility('B', True)
        np.testing.assert_array_equal(viewer.contact_mesh.points, [[2, 5, 2], [3, 5, 2]])
        viewer.set_threshold(0.5)
        assert viewer.contact_mesh is None and set(viewer.highlight_actors) == {('A', 30)}
        viewer.set_model(0)
        assert viewer.chain_meshes['A'] is mesh

        viewer.set_representation('surface')
        assert viewer.chain_meshes['A'].n_cells > 0
        assert set(viewer.chain_meshes['A']['label_seq_id']) == {10, 30}
        selected_faces = viewer.chain_meshes['A'].cell_data['label_seq_id'] == 30
        np.testing.assert_array_equal(viewer.chain_meshes['A'].cell_data['display_rgb'][selected_faces][0],
                                      pv.Color('#AA235F').int_rgb)
        assert viewer.plotter.camera_position == camera
        assert viewer.plotter.camera.parallel_scale == scale
        viewer.set_representation('cartoon')
        viewer.set_visibility('B', False)
        viewer.select_residue(None)
        viewer.full_view()
        viewer.plotter.screenshot()
        renderer = viewer.plotter.renderer
        renderer.SetWorldPoint(1, 0, 0, 1)
        renderer.WorldToDisplay()
        x, y, _ = renderer.GetDisplayPoint()
        picker = pv._vtk.vtkCellPicker()
        assert picker.Pick(x, y, 0, renderer)
        viewer._pick(None, picker)
        assert viewer.selection == ('A', 10)
        viewer.close_up()
        viewer.full_view()
        assert len(viewer.chain_actors) == 2
    finally:
        viewer.close()
    assert viewer.plotter is None and viewer.contact_mesh is None
    assert not viewer.chain_actors and not viewer.highlight_actors and not viewer._mesh_cache
    viewer.close()


def test_static_run_exports_and_detects_conflicts(study, tmp_path, monkeypatch):
    monkeypatch.setattr(ComplexViewer, 'launch', lambda *_a, **_kw: pytest.fail('Interactive window launched.'))
    source = study.analysis.input_path
    hashes = {file: sha256(file.read_bytes()).hexdigest() for file in source.iterdir()}
    settings = dict(model_rank=0, target=('A', 10), runs_root=tmp_path / 'runs',
                    resolution=(450, 330), pae_dpi=90)
    output = export_complex_run(study, 'viz', **settings)
    manifest = json.loads((output / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['milestone_2']['contact_distance_A'] == 5
    paths = sorted(output.glob('complex_*.png'))
    assert len(paths) == 4
    for path in paths:
        with Image.open(path) as image:
            assert image.size == settings['resolution']
            assert np.unique(np.asarray(image).reshape(-1, 3), axis=0).shape[0] > 15
    assert len(list(output.glob('pae_*.png'))) == len(list(output.glob('pae_*.pdf'))) == 3
    for pdf in output.glob('pae_*.pdf'):
        content = pdf.read_bytes()
        assert content.startswith(b'%PDF') and b'/Subtype /Image' in content and b'/Type /Font' in content
    assert export_complex_run(study, 'viz', **settings) == output
    assert {file: sha256(file.read_bytes()).hexdigest() for file in source.iterdir()} == hashes
    with pytest.raises(FileExistsError, match='different provenance'):
        export_complex_run(study, 'viz', **(settings | {'target': None}))
    (output / 'residue_contacts.csv').write_text('modified', encoding='utf-8')
    with pytest.raises(ValueError, match='failed checksum'):
        export_complex_run(study, 'viz', **settings)


def test_export_permission_error_leaves_run_unpublished(study, tmp_path, monkeypatch):
    def fail_to_render(*_args, **_kwargs):
        raise PermissionError('Windows denied access')

    monkeypatch.setattr(complex_export, 'export_structure_figures', fail_to_render)
    runs = tmp_path / 'runs'
    with pytest.raises(PermissionError, match='new RUN_ID and a writable RUNS_ROOT'):
        export_complex_run(study, 'retry', model_rank=0, runs_root=runs, resolution=(360, 280), pae_dpi=72)
    assert not list(runs.iterdir())
