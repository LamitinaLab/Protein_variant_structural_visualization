"""PyVista inspection of a validated single-monomer solvent-accessible surface."""

from datetime import datetime, timezone
from pathlib import Path
from warnings import warn

import numpy as np
import pyvista as pv

from src.config import Config
from src.rendering import cartoon
from src.surface_chemistry import CHARGE_LABELS, HYDROPATHY_FIELD, POLARITY_LABELS


COLOR_FIELDS = {
    'Uniform': (None, None, None, None),
    'SASA': ('sasa_A2', 'Residue SASA (Å²)', 'viridis', None),
    'RSA': ('rsa', 'Residue RSA (fraction)', 'viridis', None),
    'pLDDT': ('plddt', 'AlphaFold pLDDT (0–100)', 'cividis', (0, 100)),
    'Hydrophobicity — Kyte–Doolittle': (HYDROPATHY_FIELD, 'Kyte–Doolittle hydropathy', 'BrBG_r', (-4.5, 4.5)),
    'Polarity': ('polarity', 'Side-chain polarity', ['#d8a24c', '#288fa8', '#747987'], (-0.5, 2.5)),
    'Nominal side-chain charge': ('nominal_side_chain_charge', 'Nominal side-chain charge',
                                  ['#cf4141', '#d9dde2', '#416bcc', '#a864c4', '#747987'], (-0.5, 4.5)),
}
LEGEND_LABELS = {
    HYDROPATHY_FIELD: {-4.5: 'Hydrophilic (-4.5)', 0: '0', 4.5: 'Hydrophobic (+4.5)'},
    'polarity': {i: label.capitalize() for i, label in enumerate(POLARITY_LABELS)},
    'nominal_side_chain_charge': {i: label.capitalize() for i, label in enumerate(CHARGE_LABELS)},
}


class SurfaceViewer:
    def __init__(self, mesh: pv.PolyData, residues, protein: dict, output: Path | str):
        self.mesh = mesh
        self.residues = residues.set_index('canonical_residue')
        self.protein = protein
        self.output = Path(output)
        self.plotter = None
        self.backend = None
        self.widget = None
        self.panel = None
        self.status = None
        self.surface_actor = None
        self.cartoon_actor = None
        self.highlight_actor = None
        self.field = 'pLDDT'
        self.opacity = 1.0
        self.selected = None
        self.highlight_enabled = False
        self.inspection = ''

    def build(self, *, off_screen: bool = False):
        """Construct actors without opening a native window or notebook backend."""
        if self.plotter is not None:
            return
        self.plotter = pv.Plotter(off_screen=off_screen, window_size=(1050, 720), lighting='three lights')
        self.plotter.set_background('#121C28')
        self.plotter.enable_parallel_projection()
        self.set_coloring(self.field, render=False)
        self.plotter.enable_surface_point_picking(self.pick, show_point=False, show_message=False,
                                                  left_clicking=False, use_picker=True)
        self.plotter.view_isometric(render=False)
        self.plotter.reset_camera(render=False)

    def set_coloring(self, field: str, *, render: bool = True):
        if field not in COLOR_FIELDS:
            raise ValueError(f'Unknown surface color field: {field}')
        scalars, legend, cmap, clim = COLOR_FIELDS[field]
        if scalars is not None and scalars not in self.mesh.point_data:
            raise ValueError(f'{field} is unavailable. Open the chemistry-annotated surface export.')
        labels = LEGEND_LABELS.get(scalars)
        legend_args = {'title': legend, 'color': 'white'}
        if labels:
            legend_args.update(n_labels=0, use_opacity=False, position_x=0.24, position_y=0.12, width=0.70)
        if self.surface_actor is not None:
            previous_legend = COLOR_FIELDS[self.field][1]
            if previous_legend in self.plotter.scalar_bars:
                self.plotter.remove_scalar_bar(previous_legend, render=False)
            self.plotter.remove_actor(self.surface_actor, reset_camera=False, render=False)
        self.surface_actor = self.plotter.add_mesh(
            self.mesh, name='surface', scalars=scalars, color='#90ACC1' if scalars is None else None,
            cmap=cmap, clim=clim, opacity=self.opacity, smooth_shading=False,
            show_scalar_bar=scalars is not None, scalar_bar_args=legend_args, annotations=labels,
            n_colors=len(cmap) if isinstance(cmap, list) else 256, nan_color='#747987',
            interpolate_before_map=not isinstance(cmap, list),
            reset_camera=False, render=render)
        self.field = field

    def set_opacity(self, value: float):
        value = float(value)
        if not 0 <= value <= 1:
            raise ValueError('Surface opacity must be in [0, 1].')
        self.opacity = value
        self.surface_actor.prop.opacity = value
        self.plotter.render()

    def set_cartoon(self, visible: bool):
        if visible and self.cartoon_actor is None:
            overlay = cartoon(self.protein, Config())[0]
            self.cartoon_actor = self.plotter.add_mesh(overlay, color='#F5E4B7', smooth_shading=True,
                                                       pickable=False, reset_camera=False)
        elif self.cartoon_actor is not None:
            self.cartoon_actor.visibility = visible
            self.plotter.render()

    def pick(self, point, picker):
        """Inspect the nearest vertex of the picked triangle in the scientific mesh."""
        cell = picker.GetCellId()
        if point is None or cell < 0 or picker.GetActor() != self.surface_actor:
            return
        ids = self.mesh.get_cell(cell).point_ids
        vertex = ids[int(np.argmin(np.linalg.norm(self.mesh.points[ids] - point, axis=1)))]
        residue = int(self.mesh.point_data['canonical_residue'][vertex])
        self.inspect(residue, bool(self.mesh.point_data['ambiguous_residue'][vertex]),
                     int(self.mesh.point_data['atom_candidate_count'][vertex]))

    def inspect(self, residue: int, ambiguous: bool = False, atom_candidates: int = 1):
        if residue not in self.residues.index:
            raise ValueError(f'Canonical residue {residue} is outside this monomer.')
        row = self.residues.loc[residue]
        self.selected = residue
        message = (f'{self.protein["accession"]} {row.amino_acid}{residue}   |   SASA {row.sasa_A2:.1f} Å²   '
                   f'|   RSA {row.rsa:.3f}   |   pLDDT {row.plddt:.1f}')
        if HYDROPATHY_FIELD in row:
            value = row[HYDROPATHY_FIELD]
            hydropathy = f'{value:+.1f}' if np.isfinite(value) else 'unavailable'
            message += (f'\nKyte–Doolittle {hydropathy}   |   Polarity {row.polarity}   '
                        f'|   Nominal side-chain charge {row.nominal_side_chain_charge}')
        if row.low_confidence:
            message += '   |   Low model confidence'
        if ambiguous:
            message += '   |   Ambiguous residue ownership'
        elif atom_candidates > 1:
            message += '   |   Multiple candidate atoms'
        self.inspection = message
        self._message(message)
        self.set_highlight(self.highlight_enabled)

    def set_highlight(self, enabled: bool):
        self.highlight_enabled = enabled
        if self.highlight_actor is not None:
            self.plotter.remove_actor(self.highlight_actor, reset_camera=False, render=False)
            self.highlight_actor = None
        self.plotter.remove_actor('highlight_outline', reset_camera=False, render=False)
        if enabled and self.selected is not None:
            residue = self.protein['residues'][self.selected - 1]
            coordinates = np.asarray([atom.coord for atom in residue])
            self.highlight_actor = self.plotter.add_points(coordinates, color='#FFD34D', point_size=13,
                                                          render_points_as_spheres=True, pickable=False,
                                                          reset_camera=False, render=False)
            self.highlight_actor.prop.lighting = False
            # An outline on the solvent-accessible mesh is visible even for an opaque surface.
            faces = self.mesh.regular_faces
            positions = self.mesh.point_data['canonical_residue']
            cells = np.flatnonzero(np.any(positions[faces] == self.selected, axis=1))
            if len(cells):
                patch = self.mesh.extract_cells(cells).extract_surface(algorithm='dataset_surface')
                outline = patch.extract_feature_edges(boundary_edges=True, feature_edges=False,
                                                      non_manifold_edges=False, manifold_edges=False)
                if outline.n_cells:
                    self.plotter.add_mesh(outline, name='highlight_outline', color='#FFD34D', line_width=3,
                                          pickable=False, reset_camera=False, render=False)
        self.plotter.render()

    def _message(self, message: str):
        self.plotter.add_text(message, name='inspection', position='lower_left', font_size=10, color='white')
        if self.status is not None:
            self.status.value = message

    def reset_camera(self):
        self.plotter.view_isometric(render=False)
        self.plotter.reset_camera()

    def screenshot(self) -> Path:
        self.output.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
        file = self.output / f'surface_{stamp}.png'
        self.plotter.screenshot(file)
        self._message(f'Saved {file}')
        return file

    def _native_controls(self):
        for key, (field, (scalars, *_)) in enumerate(COLOR_FIELDS.items(), 1):
            if scalars is None or scalars in self.mesh.point_data:
                self.plotter.add_key_event(str(key), lambda field=field: self.set_coloring(field))
        self.plotter.add_key_event('c', lambda: self.set_cartoon(not self.cartoon_actor or not self.cartoon_actor.visibility))
        self.plotter.add_key_event('h', lambda: self.set_highlight(not self.highlight_enabled))
        self.plotter.add_key_event('r', self.reset_camera)
        self.plotter.add_key_event('s', self.screenshot)
        self.plotter.add_slider_widget(self.set_opacity, (0, 1), value=self.opacity, title='Surface opacity',
                                       pointa=(0.63, 0.9), pointb=(0.96, 0.9), color='white')
        self.plotter.add_text('Right-click to inspect | 1 Uniform  2 SASA  3 RSA  4 pLDDT\n'
                              '5 Hydropathy  6 Polarity  7 Nominal charge\n'
                              'C Cartoon  H Highlight  R Reset  S Screenshot', position='upper_left',
                              font_size=10, color='white', name='controls')

    def _notebook_controls(self):
        import ipywidgets as widgets

        options = [field for field, (scalars, *_) in COLOR_FIELDS.items()
                   if scalars is None or scalars in self.mesh.point_data]
        colors = widgets.Dropdown(options=options, value=self.field, description='Color',
                                  layout=widgets.Layout(width='335px'))
        opacity = widgets.FloatSlider(value=self.opacity, min=0, max=1, step=0.05, description='Opacity',
                                      continuous_update=False)
        overlay = widgets.Checkbox(value=False, description='Cartoon')
        highlight = widgets.Checkbox(value=False, description='Highlight residue')
        residue = widgets.BoundedIntText(min=1, max=len(self.residues), value=1, description='Residue')
        inspect = widgets.Button(description='Inspect residue')
        reset = widgets.Button(description='Reset camera')
        screenshot = widgets.Button(description='Save PNG')
        close = widgets.Button(description='Close viewer')
        self.status = widgets.Textarea(value='Right-click the surface to inspect a residue.', disabled=True,
                                       layout=widgets.Layout(width='100%', height='55px'))

        def control(action, argument):
            try:
                action(argument)
            except (ValueError, RuntimeError, OSError) as exc:
                self.status.value = str(exc)

        for widget, action in ((colors, self.set_coloring), (opacity, self.set_opacity),
                               (overlay, self.set_cartoon), (highlight, self.set_highlight)):
            widget.observe(lambda event, action=action: control(action, event['new']), names='value')
        inspect.on_click(lambda _: control(self.inspect, residue.value))
        reset.on_click(lambda _: self.reset_camera())
        screenshot.on_click(lambda _: control(lambda _value: self.screenshot(), None))
        close.on_click(lambda _: self.close())
        self.panel = widgets.VBox([widgets.HBox([colors, opacity]), widgets.HBox([overlay, highlight]),
                                   widgets.HBox([residue, inspect, reset, screenshot, close]), self.status])

    def launch(self, backend: str = 'auto'):
        if backend not in ('auto', 'trame', 'native'):
            raise ValueError('Viewer backend must be auto, trame, or native.')
        self.close()
        try:
            self.build()
            if backend in ('auto', 'trame'):
                try:
                    from IPython.display import display

                    self._notebook_controls()
                    # Server rendering keeps VTK's Python picking callbacks active.
                    self.widget = self.plotter.show(jupyter_backend='server', return_viewer=True, auto_close=False)
                    display(self.panel, self.widget)
                    self.backend = 'trame'
                    return self
                except Exception as exc:
                    self.close()
                    if backend == 'trame':
                        raise RuntimeError('Trame viewer unavailable. Check PyVista Jupyter extras and ipywidgets '
                                           'in this kernel, or use the native backend.') from exc
                    warn(f'Trame unavailable ({exc}); opening the native surface viewer.', stacklevel=2)
                    self.build()
            self.backend = 'native'
            self._native_controls()
            self.plotter.show(jupyter_backend='none', auto_close=False)
            return self
        except Exception:
            self.close()
            raise

    def close(self):
        if self.widget is not None and hasattr(self.widget, 'close'):
            self.widget.close()
        if self.panel is not None:
            for row in self.panel.children:
                for child in getattr(row, 'children', ()):
                    child.close()
                row.close()
            self.panel.close()
        if self.plotter is not None:
            self.plotter.close()
        self.plotter = self.widget = self.panel = self.status = None
        self.surface_actor = self.cartoon_actor = self.highlight_actor = None
        self.backend = None
