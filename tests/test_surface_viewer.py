"""Off-screen VTK rendering and controls for the protein surface viewer."""

from pathlib import Path

import numpy as np
import pandas as pd
import pyvista as pv
import pytest
from vtkmodules.vtkRenderingCore import vtkCellPicker

from src.surface_chemistry import annotate_residues, annotate_vertices
from src.surface_inputs import validate_model
from src.surface_viewer import COLOR_FIELDS, LEGEND_LABELS, SurfaceViewer


FIXTURE = Path(__file__).resolve().parent / 'fixtures/surface_spop'


def _viewer(tmp_path):
    protein, _ = validate_model(FIXTURE, 'O43791')
    center = protein['residues'][0]['CA'].coord
    mesh = pv.Sphere(radius=3.5, center=center, theta_resolution=24, phi_resolution=24)
    first = mesh.points[:, 0] < center[0]
    residues = pd.DataFrame(dict(canonical_residue=[1, 2], amino_acid=['M', 'S'], sasa_A2=[88., 25.],
                                 rsa=[0.28, 0.22], plddt=[48., 82.], low_confidence=[True, False]))
    mesh.point_data['canonical_residue'] = np.where(first, 1, 2)
    mesh.point_data['ambiguous_residue'] = np.ones(mesh.n_points, dtype=bool)
    mesh.point_data['atom_candidate_count'] = np.full(mesh.n_points, 2)
    for field in ('sasa_A2', 'rsa', 'plddt'):
        mesh.point_data[field] = np.where(first, *residues[field])
    table = annotate_residues(residues)
    annotate_vertices(mesh, table)
    return SurfaceViewer(mesh, table, protein, tmp_path / 'screenshots')


def test_offscreen_render_pick_controls_and_cleanup(tmp_path):
    viewer = _viewer(tmp_path)
    try:
        viewer.build(off_screen=True)
        viewer.plotter.show(auto_close=False)
        camera = viewer.plotter.camera_position
        for field, legend in (('SASA', 'Residue SASA (Å²)'), ('RSA', 'Residue RSA (fraction)'),
                              ('pLDDT', 'AlphaFold pLDDT (0–100)'), ('Uniform', None)):
            viewer.set_coloring(field)
            assert viewer.plotter.camera_position == camera
            assert list(viewer.plotter.scalar_bars.keys()) == ([] if legend is None else [legend])
        viewer.set_opacity(0.45)
        assert viewer.surface_actor.prop.opacity == pytest.approx(0.45)
        viewer.set_cartoon(True)
        assert viewer.cartoon_actor.visibility
        viewer.set_cartoon(False)
        assert not viewer.cartoon_actor.visibility
        assert viewer.plotter.camera_position == camera

        picker = vtkCellPicker()
        width, height = viewer.plotter.window_size
        assert picker.Pick(width // 2, height // 2, 0, viewer.plotter.renderer)
        viewer.pick(np.array(picker.GetPickPosition()), picker)
        assert 'Ambiguous residue ownership' in viewer.inspection
        assert 'SASA' in viewer.inspection
        viewer.set_highlight(True)
        assert viewer.highlight_actor is not None
        viewer.inspect(1)
        assert 'Low model confidence' in viewer.inspection
        assert 'Kyte–Doolittle +1.9' in viewer.inspection
        assert 'Polarity nonpolar' in viewer.inspection
        assert 'Nominal side-chain charge neutral' in viewer.inspection
        viewer.set_cartoon(True)
        highlight = viewer.highlight_actor
        for field in ('Hydrophobicity — Kyte–Doolittle', 'Polarity', 'Nominal side-chain charge'):
            viewer.set_coloring(field)
            scalars, legend, _, limits = COLOR_FIELDS[field]
            lut = viewer.surface_actor.mapper.lookup_table
            assert lut.scalar_range == limits
            # Read the VTK record count directly, including with VTK 9.7 where
            # PyVista's annotations getter can iterate over unused capacity.
            labels = {lut.GetAnnotatedValue(i).ToDouble(): lut.GetAnnotation(i)
                      for i in range(lut.GetNumberOfAnnotatedValues())}
            assert labels == LEGEND_LABELS[scalars]
            assert list(viewer.plotter.scalar_bars.keys()) == [legend]
            assert viewer.plotter.camera_position == camera
            assert viewer.surface_actor.prop.opacity == pytest.approx(0.45)
            assert viewer.cartoon_actor.visibility
            assert viewer.highlight_actor is highlight
        assert viewer.plotter.camera_position == camera
        assert viewer.screenshot().read_bytes().startswith(b'\x89PNG\r\n\x1a\n')
        viewer.reset_camera()
    finally:
        viewer.close()
    assert viewer.plotter is None


def test_explicit_trame_failure_closes_plotter(tmp_path, monkeypatch):
    viewer = _viewer(tmp_path)

    def unavailable():
        raise ImportError('unavailable in this test')

    monkeypatch.setattr(viewer, '_notebook_controls', unavailable)
    with pytest.raises(RuntimeError, match='Trame viewer unavailable'):
        viewer.launch('trame')
    assert viewer.plotter is None
