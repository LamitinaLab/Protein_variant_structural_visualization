"""PyVista scenes, notebook controls, and static views for validated complexes."""

from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from html import escape
from itertools import combinations, cycle
from pathlib import Path
import colorsys
from warnings import warn

import numpy as np
from PIL import Image, ImageDraw
import pyvista as pv
from tqdm.auto import tqdm

from src.complex_contacts import ComplexContacts, ResidueKey, chain_label, is_heavy, residue_key
from src.complex_geometry import SURFACE_SPACING_ANGSTROM, cartoon_mesh, stick_mesh, surface_mesh
from src.rendering import font


COLOR_MODES = ('chain', 'plddt', 'interface')
REPRESENTATIONS = ('cartoon', 'surface')
CONTACT_LINE_MODES = ('off', 'selected', 'all')
CHAIN_COLORS = ('#387FD9', '#E58B35', '#228C62', '#9C55AA', '#BA4855', '#278E9A', '#9B7553', '#C65E9B')
PLDDT_COLORS = ('#FF7D45', '#FFDB13', '#65CBF3', '#0053D6')
PLDDT_LEGEND = ('0 ≤ pLDDT < 50', '50 ≤ pLDDT < 70', '70 ≤ pLDDT < 90', '90 ≤ pLDDT ≤ 100')
SELECTED_COLOR = '#AA235F'
CONTACT_COLOR = '#8452B0'


@dataclass(frozen=True)
class ComplexRenderSettings:
    surface_spacing_A: float = SURFACE_SPACING_ANGSTROM
    atom_radius_A: float = 0.26
    stick_radius_A: float = 0.15
    close_up_opacity: float = 0.18
    contact_line_width: float = 3.0
    distance_labels: bool = True
    dashed_lines: bool = True

    def __post_init__(self):
        sizes = (self.surface_spacing_A, self.atom_radius_A, self.stick_radius_A, self.contact_line_width)
        if not np.isfinite(sizes).all() or min(sizes) <= 0:
            raise ValueError('Surface spacing, atom and stick radii, and line width must be finite and positive.')
        if not 0 <= self.close_up_opacity <= 1:
            raise ValueError('Close-up context opacity must be in [0, 1].')


def _segments(points):
    connectivity = np.column_stack((np.full(len(points) // 2, 2), np.arange(len(points)).reshape(-1, 2)))
    return pv.PolyData(points, lines=connectivity.ravel())


def _dashed_segments(points):
    pieces = []
    for a, b in points.reshape(-1, 2, 3):
        count = max(3, int(np.linalg.norm(b - a) / 0.30))
        count += (count + 1) % 2  # End with a visible segment at each atom.
        knots = np.linspace(a, b, count + 1)
        pieces.extend(knots)
    return _segments(np.asarray(pieces))


def plddt_rgb(values) -> np.ndarray:
    """Map scores into [0, 50), [50, 70), [70, 90), and [90, 100]."""
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all() or ((values < 0) | (values > 100)).any():
        raise ValueError('Structural pLDDT values must be finite scores in [0, 100].')
    palette = np.array([pv.Color(color).int_rgb for color in PLDDT_COLORS], dtype=np.uint8)
    return palette[np.searchsorted([50, 70, 90], values, side='right')]


def _chain_color(index):
    if index < len(CHAIN_COLORS):
        return pv.Color(CHAIN_COLORS[index])
    return pv.Color(colorsys.hsv_to_rgb((index * 0.61803398875) % 1, 0.7, 0.8))


def _muted(color):
    return pv.Color(tuple(0.35 * np.array(color.float_rgb) + 0.65))


class ComplexViewer:
    """One render window with chain-instance actors and rank-local mesh ownership."""

    def __init__(self, contacts: ComplexContacts, model_rank: int, *, color_mode='chain',
                 representation='cartoon', contact_lines='off', background='white',
                 resolution=(1100, 760), progress=False, height=620, settings=None):
        contacts.model(model_rank)
        if color_mode not in COLOR_MODES or representation not in REPRESENTATIONS:
            raise ValueError('Choose chain, plddt, or interface coloring and cartoon or surface representation.')
        if contact_lines not in CONTACT_LINE_MODES:
            raise ValueError('Choose off, selected, or all contact lines.')
        if len(resolution) != 2 or any(type(n) is not int or n <= 0 for n in resolution):
            raise ValueError('Resolution must contain two positive pixel counts.')
        self.contacts = contacts
        self.rank = model_rank
        self.color_mode = color_mode
        self.representation = representation
        self.contact_line_mode = contact_lines
        self.resolution = resolution
        if type(height) is not int or height <= 0:
            raise ValueError('Viewer height must be a positive integer in pixels.')
        self.height = height
        self.settings = settings if settings is not None else ComplexRenderSettings()
        self.close_up_opacity = self.settings.close_up_opacity
        self.background = pv.Color(background)
        self.foreground = '#182736' if sum(self.background.float_rgb) > 1.5 else '#F1F4F7'
        self.progress = progress
        self.chains = tuple(self.model.structure.chains)
        self.colors = {chain: _chain_color(i) for i, chain in enumerate(self.chains)}
        self.visible = dict.fromkeys(self.chains, True)
        self.opacity = dict.fromkeys(self.chains, 1.0)
        self.selection: ResidueKey | None = None
        self.plotter = self.backend = self.widget = self.panel = None
        self.chain_actors = {}
        self.chain_meshes = {}
        self.highlight_actors = {}
        self.contact_mesh = None
        self._overlay_actors = []
        self._mesh_cache = OrderedDict()
        self._widgets = []
        self._status_widget = self._native_status = None
        self._selection_widget = None
        self._confidence_widget = self._inspection_widget = self._legend_widget = None
        self._report_state = None
        self._atoms = {}
        self._in_close_up = False

    @property
    def model(self):
        return self.contacts.model(self.rank)

    def _meshes(self, rank, representation):
        if rank in self._mesh_cache:
            self._mesh_cache.move_to_end(rank)
        else:
            self._mesh_cache[rank] = {}
            if len(self._mesh_cache) > 2:
                self._mesh_cache.popitem(last=False)
        ranked = self._mesh_cache[rank]
        if representation not in ranked:
            atoms = defaultdict(list)
            for atom in self.contacts.model(rank).structure.atoms:
                atoms[atom.residue.label_chain].append(atom)
            meshes = {}
            show_progress = self.progress and representation == 'surface'
            for chain in tqdm(self.chains, desc=f'Building rank {rank} surfaces', unit='chain', disable=not show_progress):
                mesh = (cartoon_mesh(atoms[chain]) if representation == 'cartoon'
                        else surface_mesh(atoms[chain], spacing=self.settings.surface_spacing_A))
                if mesh is not None:
                    meshes[chain] = mesh
            ranked[representation] = meshes
        return ranked[representation]

    def _colors_for_mesh(self, mesh, chain):
        if self.color_mode == 'plddt':
            colors = plddt_rgb(mesh.cell_data['cif_plddt'])
        elif self.color_mode == 'chain':
            colors = np.tile(np.array(self.colors[chain].int_rgb, dtype=np.uint8), (mesh.n_cells, 1))
        else:
            ids = [key[1] for key in self.contacts.result(self.rank).residues_by_chain[chain]]
            interface = np.isin(mesh.cell_data['label_seq_id'], ids)
            colors = np.where(interface[:, None], self.colors[chain].int_rgb,
                              _muted(self.colors[chain]).int_rgb).astype(np.uint8)
        if self.selection is not None and self.selection[0] == chain:
            colors[mesh.cell_data['label_seq_id'] == self.selection[1]] = pv.Color(SELECTED_COLOR).int_rgb
        return colors

    def _update_colors(self):
        for chain, mesh in self.chain_meshes.items():
            mesh.cell_data['display_rgb'] = self._colors_for_mesh(mesh, chain)

    def _replace_chain_actors(self, meshes):
        for actor in self.chain_actors.values():
            self.plotter.remove_actor(actor, reset_camera=False, render=False)
        self.chain_actors = {}
        self.chain_meshes = meshes
        for chain, mesh in meshes.items():
            mesh.cell_data['display_rgb'] = self._colors_for_mesh(mesh, chain)
            actor = self.plotter.add_mesh(mesh, scalars='display_rgb', preference='cell', rgb=True,
                                          opacity=self._display_opacity(chain), ambient=0.34, specular=0.13,
                                          show_scalar_bar=False, reset_camera=False, render=False, copy_mesh=False)
            actor.visibility = self.visible[chain]
            actor.prop.interpolation = 'Phong'
            self.chain_actors[chain] = actor

    def _legend_entries(self):
        if self.color_mode == 'plddt':
            labels = list(zip(PLDDT_LEGEND, PLDDT_COLORS, strict=True))[::-1]
        else:
            labels = [(chain_label(chain, self.contacts.names), self.colors[chain]) for chain in self.chains]
            if self.color_mode == 'interface':
                labels.append(('Saturated color = contact', self.foreground))
        if self.selection is not None:
            labels.append(('Selected residue', SELECTED_COLOR))
        if self.contact_mesh is not None:
            labels.append(('Closest atom pair', CONTACT_COLOR))
        # Preserve screen space in large assemblies. Controls list every chain instance.
        return labels[:10]

    def _legend(self):
        labels = self._legend_entries()
        self.plotter.remove_legend()
        if self._legend_widget is not None:
            self._legend_widget.value = ' '.join(
                f'<span style="display:inline-block;margin:0 .7em .2em 0">'
                f'<span style="color:{pv.Color(color).hex_rgb}">■</span> {escape(label)}</span>'
                for label, color in labels)
            return
        self.plotter.add_legend(labels, loc='upper right', face='rectangle',
                                bcolor=self.background, background_opacity=0.9,
                                size=(0.23, min(0.34, 0.038 * len(labels) + 0.025)), font_family='arial')
        self.plotter.renderer.legend.GetEntryTextProperty().SetColor(self.foreground_rgb)

    @property
    def foreground_rgb(self):
        return pv.Color(self.foreground).float_rgb

    def _index_atoms(self):
        atoms = defaultdict(list)
        for atom in self.model.structure.atoms:
            if is_heavy(atom):
                atoms[residue_key(atom.residue)].append(atom)
        self._atoms = atoms

    def _selection_keys(self):
        if self.selection is None or not self.visible[self.selection[0]]:
            return []
        partners = self.contacts.result(self.rank).involving(self.selection)
        return [self.selection, *(residue_key(c.atom_b.residue) for c in partners
                                  if self.visible[c.atom_b.residue.label_chain])]

    def _residue_label(self, key):
        residue = self.model.structure.residues[key]
        name = self.contacts.names[key[0]]
        if list(self.contacts.names.values()).count(name) > 1:
            name = f'{name} ({key[0]})'
        return f'{name} {residue.amino_acid}{residue.sequence_position}'

    def _refresh_overlays(self):
        for actor in (*self.highlight_actors.values(), *self._overlay_actors):
            self.plotter.remove_actor(actor, reset_camera=False, render=False)
        self.highlight_actors = {}
        self._overlay_actors = []
        self.contact_mesh = None
        positions, labels = [], []
        for key in self._selection_keys():
            atoms = self._atoms.get(key, [])
            if not atoms:
                continue
            color = SELECTED_COLOR if key == self.selection else self.colors[key[0]]
            mesh = stick_mesh(atoms, carbon_color=color, atom_radius=self.settings.atom_radius_A,
                              stick_radius=self.settings.stick_radius_A)
            self.highlight_actors[key] = self.plotter.add_mesh(
                mesh, scalars='display_rgb', rgb=True, preference='cell', pickable=False,
                reset_camera=False, render=False, ambient=0.38)
            self.highlight_actors[key].prop.interpolation = 'Phong'
            if len(labels) < 9:
                anchor = next((a for a in atoms if a.name == 'CA'), atoms[0])
                positions.append(anchor.coordinates)
                labels.append(self._residue_label(key))

        result = self.contacts.result(self.rank) if self.contact_line_mode != 'off' else None
        lines = ()
        if self.contact_line_mode == 'all':
            lines = result.pairs
        elif self.contact_line_mode == 'selected' and self.selection is not None:
            lines = result.involving(self.selection)
        lines = [c for c in lines if self.visible[c.atom_a.residue.label_chain]
                 and self.visible[c.atom_b.residue.label_chain]]
        if lines:
            points = np.array([a.coordinates for c in lines for a in (c.atom_a, c.atom_b)])
            self.contact_mesh = _segments(points)
            display_mesh = _dashed_segments(points) if self.settings.dashed_lines else self.contact_mesh
            actor = self.plotter.add_mesh(display_mesh, color=CONTACT_COLOR,
                                          line_width=self.settings.contact_line_width * max(1, self.resolution[1] / 850),
                                          reset_camera=False, render=False, pickable=False)
            self._overlay_actors.append(actor)
            if self.contact_line_mode == 'selected' and self.settings.distance_labels:
                for contact, ends in zip(lines[:6], points.reshape(-1, 2, 3), strict=False):
                    positions.append(ends.mean(axis=0))
                    labels.append(f'{contact.distance_A:.2f} Å')
        if positions:
            labels_actor = self.plotter.add_point_labels(
                positions, labels, show_points=False, always_visible=True, shape='rounded_rect',
                shape_color=self.background, shape_opacity=0.85, text_color=self.foreground,
                font_size=max(13, round(self.resolution[1] * 0.023)),
                reset_camera=False, render=False, name='complex_residue_labels',
                justification_horizontal='left', justification_vertical='bottom')
            self._overlay_actors.append(labels_actor)
        self._legend()

    def _live_reports(self):
        state = (self.rank, self.contacts.distance_A, self.selection)
        if self._confidence_widget is None or self._report_state == state:
            return
        confidence = self.model.confidence
        summary = confidence.summary

        def score(number, digits=2):
            return '—' if number is None or not np.isfinite(number) else f'{number:.{digits}f}'

        metrics = [f'{label} {score(summary.get(key))}' for key, label in
                   [('ptm', 'pTM'), ('iptm', 'ipTM'), ('ranking_score', 'Ranking score')]]
        clash = summary.get('has_clash')
        metrics.append(f"Server clash flag {'—' if clash is None else 'yes' if clash else 'no'}")
        matrix = summary.get('chain_pair_iptm')
        if matrix is not None:
            for (i, a), (j, b) in combinations(enumerate(confidence.summary_chains), 2):
                scores = score(matrix[i][j])
                if matrix[i][j] != matrix[j][i]:
                    scores = f'{escape(a)}→{escape(b)} {scores}, {escape(b)}→{escape(a)} {score(matrix[j][i])}'
                metrics.append(f'Pair ipTM {escape(a)} / {escape(b)} {scores}')
        result = self.contacts.result(self.rank)
        counts = ' · '.join(f'{escape(chain_label(c, self.contacts.names))} {len(keys)}'
                            for c, keys in result.residues_by_chain.items())
        self._confidence_widget.value = (
            f'<b>Server rank {self.rank} · Structural confidence</b><br>' + ' · '.join(metrics)
            + f'<br><b>Geometric contacts at ≤ {self.contacts.distance_A:g} Å</b> · '
              f'{len(result.pairs)} pairs · Interface residues {counts}')

        if self.selection is None:
            self._inspection_widget.value = '<b>Residue inspection</b> · Select or right-click a residue.'
        else:
            target = escape(self._residue_label(self.selection))
            rows = self.contacts.table(self.rank, self.selection)
            heading = f'<b>Residue inspection · {target}</b>'
            if rows.empty:
                self._inspection_widget.value = heading + '<br>No geometric contacts at the current cutoff.'
            else:
                headers = ('Partner', 'Distance (Å) / atoms', 'Cα pLDDT target / partner',
                           'PAE target→partner / partner→target (Å)')
                body = []
                for row in rows.itertuples(index=False):
                    partner = escape(self._residue_label((row.b_label_chain, row.b_label_seq_id)))
                    values = (partner, f'{row.distance_A:.3f} / {escape(row.a_atom_name)}–{escape(row.b_atom_name)}',
                              f'{score(row.a_ca_plddt)} / {score(row.b_ca_plddt)}',
                              f'{score(row.pae_align_a_score_b_A, 1)} / {score(row.pae_align_b_score_a_A, 1)}')
                    body.append('<tr>' + ''.join(f'<td>{value}</td>' for value in values) + '</tr>')
                self._inspection_widget.value = (heading + '<br><small>PAE: alignment reference → scored residue</small>'
                    '<table style="width:100%;white-space:normal"><thead><tr>'
                    + ''.join(f'<th>{header}</th>' for header in headers) + '</tr></thead><tbody>'
                    + ''.join(body) + '</tbody></table>')
        self._report_state = state

    def _status(self, message=None):
        if message is None:
            message = f'Server rank {self.rank} · {self.representation} · {self.contacts.distance_A:g} Å cutoff'
            if self.selection is not None:
                residue = self.model.structure.residues[self.selection]
                count = len(self.contacts.result(self.rank).involving(self.selection))
                message += f' · {self.contacts.describe_residue(residue)} · {count} geometric contacts'
                if self.selection not in self._atoms:
                    message += ' · No observed heavy atoms in this model'
        if self._status_widget is not None:
            self._status_widget.value = escape(message)
        if self._native_status is not None:
            self._native_status.SetInput(message)

    def _render(self):
        self._status()
        self._live_reports()
        self.plotter.reset_camera_clipping_range()
        self.plotter.render()

    def build(self, *, off_screen=False):
        """Build once. Offscreen rendering creates no visible interactive window."""
        if self.plotter is not None:
            return self
        try:
            self.plotter = pv.Plotter(off_screen=off_screen, window_size=self.resolution, lighting='three lights')
            self.plotter.set_background(self.background)
            self.plotter.enable_parallel_projection()
            self.plotter.enable_anti_aliasing('msaa', multi_samples=4)
            self._index_atoms()
            self._replace_chain_actors(self._meshes(self.rank, self.representation))
            self._refresh_overlays()
            self.reset_camera()
        except Exception:
            self.close()
            raise
        return self

    def set_model(self, rank: int):
        self.contacts.model(rank)
        if rank != self.rank:
            meshes = self._meshes(rank, self.representation)
            self.rank = rank
            self._index_atoms()
            if self.selection not in self.model.structure.residues:
                self.selection = None
            self._replace_chain_actors(meshes)
            self._refresh_overlays()
            if self._in_close_up and self.selection in self.highlight_actors:
                self.close_up()
            else:
                self._render()

    def set_representation(self, representation: str):
        if representation not in REPRESENTATIONS:
            raise ValueError('Choose cartoon or surface representation.')
        if representation != self.representation:
            meshes = self._meshes(self.rank, representation)
            self.representation = representation
            self._replace_chain_actors(meshes)
            self._render()

    def set_coloring(self, mode: str):
        if mode not in COLOR_MODES:
            raise ValueError('Choose chain, plddt, or interface coloring.')
        self.color_mode = mode
        self._update_colors()
        self._legend()
        self._render()

    def set_threshold(self, distance_A: float):
        self.contacts.set_threshold(distance_A)
        self._refresh_overlays()
        self.set_coloring(self.color_mode)
        if self._in_close_up and self.selection in self.highlight_actors:
            self.close_up()

    def set_visibility(self, chain: str, visible: bool):
        if chain not in self.visible:
            raise ValueError(f'Unknown label chain ID: {chain!r}.')
        self.visible[chain] = bool(visible)
        if chain in self.chain_actors:
            self.chain_actors[chain].visibility = self.visible[chain]
        self._refresh_overlays()
        self._render()

    def set_opacity(self, chain: str, opacity: float):
        if chain not in self.opacity or not 0 <= opacity <= 1:
            raise ValueError('Choose an existing chain and opacity in [0, 1].')
        self.opacity[chain] = opacity
        if chain in self.chain_actors:
            self.chain_actors[chain].prop.opacity = self._display_opacity(chain)
        self._render()

    def _display_opacity(self, chain):
        return self.opacity[chain] * (self.close_up_opacity if self._in_close_up else 1)

    def _apply_opacity(self):
        for chain, actor in self.chain_actors.items():
            actor.prop.opacity = self._display_opacity(chain)

    def set_close_up_opacity(self, opacity: float):
        if not 0 <= opacity <= 1:
            raise ValueError('Close-up context opacity must be in [0, 1].')
        self.close_up_opacity = opacity
        self._apply_opacity()
        self._render()

    def set_contact_lines(self, mode: str):
        if mode not in CONTACT_LINE_MODES:
            raise ValueError('Choose off, selected, or all contact lines.')
        self.contact_line_mode = mode
        self._refresh_overlays()
        self._render()

    def select_residue(self, key: ResidueKey | None):
        if key is not None and key not in self.model.structure.residues:
            raise ValueError(f'Unknown label chain and residue ID: {key!r}.')
        self.selection = key
        self._refresh_overlays()
        self._update_colors()
        if self._selection_widget is not None and self._selection_widget.value != key:
            self._selection_widget.value = key
        if self._in_close_up:
            if key in self.highlight_actors:
                self.close_up()
            else:
                self.full_view()
        else:
            self._render()

    def _pick(self, _point, picker):
        cell = picker.GetCellId()
        if cell < 0:
            return
        actor = picker.GetActor()
        for chain, candidate in self.chain_actors.items():
            if actor == candidate and self.visible[chain]:
                label = int(self.chain_meshes[chain].cell_data['label_seq_id'][cell])
                self.select_residue((chain, label))
                return

    def reset_camera(self):
        self.plotter.camera_position = 'iso'
        self.full_view()

    def full_view(self):
        """Fit the displayed complex while preserving the current orientation."""
        self._in_close_up = False
        self._apply_opacity()
        visible_meshes = [mesh for chain, mesh in self.chain_meshes.items() if self.visible[chain]]
        if visible_meshes:
            self._frame_points(np.concatenate([mesh.points for mesh in visible_meshes]), padding=0.5, fill=0.79)
        self._render()

    def _frame_points(self, points, *, padding, fill):
        camera = self.plotter.camera
        points = np.asarray(points)
        lo, hi = points.min(axis=0) - padding, points.max(axis=0) + padding
        self.plotter.reset_camera(bounds=np.column_stack((lo, hi)).ravel(), render=False)
        forward = np.asarray(camera.direction)
        right = np.cross(forward, camera.up)
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        axes = np.stack((right, up))
        projected = points @ axes.T
        low, high = projected.min(axis=0), projected.max(axis=0)
        shift = ((low + high) / 2 - np.asarray(camera.focal_point) @ axes.T) @ axes
        camera.position = np.asarray(camera.position) + shift
        camera.focal_point = np.asarray(camera.focal_point) + shift
        width, height = self.plotter.window_size
        aspect = min(width / height, 1.0)
        half_width, half_height = (high - low) / 2 + padding
        camera.parallel_scale = max(half_width / aspect, half_height) / fill

    def close_up(self):
        points = [a.coordinates for key in self._selection_keys() for a in self._atoms.get(key, [])]
        if not points:
            raise ValueError('Select a visible residue with observed heavy atoms to open a close-up.')
        self._frame_points(points, padding=max(1.15, self.settings.atom_radius_A * 2), fill=0.72)
        self._in_close_up = True
        self._apply_opacity()
        self._render()

    def _notebook_controls(self):
        import ipywidgets as widgets

        def apply(action, *args):
            try:
                action(*args)
            except (ValueError, RuntimeError, OSError, MemoryError) as exc:
                self._status(str(exc))

        def observe(widget, action):
            widget.observe(lambda change: apply(action, change['new']), names='value')
            return widget

        def button(label, action):
            widget = widgets.Button(description=label)
            widget.on_click(lambda _: apply(action))
            return widget

        width = widgets.Layout(width='185px', max_width='100%')

        def row(children):
            return widgets.Box(children, layout=widgets.Layout(display='flex', flex_flow='row wrap', align_items='center'))

        model = observe(widgets.Dropdown(options=list(self.contacts.models), value=self.rank,
                                         description='Server rank', layout=width), self.set_model)
        color = observe(widgets.Dropdown(options=COLOR_MODES, value=self.color_mode,
                                         description='Color', layout=width), self.set_coloring)
        rep = observe(widgets.Dropdown(options=REPRESENTATIONS, value=self.representation,
                                       description='Display', layout=width), self.set_representation)
        lines = observe(widgets.Dropdown(options=CONTACT_LINE_MODES, value=self.contact_line_mode,
                                         description='Lines', layout=width), self.set_contact_lines)
        threshold = widgets.FloatText(value=self.contacts.distance_A, description='Cutoff (Å)', layout=width)
        set_threshold = button('Apply cutoff', lambda: self.set_threshold(threshold.value))
        residues = [('Clear selection', None), *((self.contacts.describe_residue(res), key)
                                                  for key, res in self.model.structure.residues.items())]
        self._selection_widget = widgets.Dropdown(options=residues, value=self.selection, description='Residue',
                                                  layout=widgets.Layout(width='370px', max_width='100%'))
        observe(self._selection_widget, lambda key: self.select_residue(key) if key != self.selection else None)
        rows = [row([model, color, rep]), row([lines, threshold, set_threshold])]
        chain_rows = []
        for chain in self.chains:
            show = observe(widgets.Checkbox(value=self.visible[chain], description=chain_label(chain, self.contacts.names),
                                            layout=width), lambda value, c=chain: self.set_visibility(c, value))
            opacity = observe(widgets.FloatSlider(value=self.opacity[chain], min=0, max=1, step=0.05,
                                                  description='Opacity', continuous_update=False, layout=width),
                              lambda value, c=chain: self.set_opacity(c, value))
            chain_rows.append(row([show, opacity]))
        context = observe(widgets.FloatSlider(value=self.close_up_opacity, min=0, max=1, step=0.05,
                                               description='Context opacity', style={'description_width': 'initial'},
                                               continuous_update=False, layout=width), self.set_close_up_opacity)
        rows += [row([self._selection_widget, button('Close-up', self.close_up), context]),
                 row([button('Full complex', self.full_view), button('Reset camera', self.reset_camera),
                      button('Close viewer', self.close)])]
        chains_panel = widgets.VBox(chain_rows)
        chains = widgets.Accordion(children=[chains_panel], titles=['Chain visibility and opacity'], selected_index=None)
        self._status_widget = widgets.HTML()
        self._confidence_widget = widgets.HTML()
        self._inspection_widget = widgets.HTML()
        self._legend_widget = widgets.HTML()
        self._widgets = [*(child for box in (*rows, *chain_rows) for child in box.children), *rows, *chain_rows,
                         chains_panel, chains, self._status_widget, self._confidence_widget,
                         self._inspection_widget, self._legend_widget]
        self.panel = widgets.VBox([*rows, chains, self._confidence_widget, self._status_widget, self._legend_widget],
                                  layout=widgets.Layout(width='100%'))
        self._legend()
        self._status()
        self._live_reports()

    def _native_controls(self):
        # Iterators keep the active chain and option order independent of the actual chain IDs.
        choices = cycle(self.chains)
        self._active_chain = next(choices)
        self._native_status = self.plotter.add_text('', position='upper_left', color=self.foreground, font_size=10)
        self.plotter.add_text('Right-click residue · M model · C color · B display · K chain · V hide/show\n'
                              'D/U opacity · L lines · Home full · End close-up · R reset · Q close',
                              position='lower_left', color=self.foreground, font_size=10)

        def cycle_option(values, value, action):
            values = tuple(values)
            action(values[(values.index(value) + 1) % len(values)])

        def active_chain():
            self._active_chain = next(choices)
            self._status(f'Active chain: {chain_label(self._active_chain, self.contacts.names)}')
            self.plotter.render()

        def change_opacity(delta):
            self.set_opacity(self._active_chain, float(np.clip(self.opacity[self._active_chain] + delta, 0, 1)))

        def set_key(key, action):
            def apply():
                try:
                    action()
                except (ValueError, RuntimeError, OSError, MemoryError) as exc:
                    self._status(str(exc))
                    self.plotter.render()
            self.plotter.add_key_event(key, apply)

        for key, action in {
            'm': lambda: cycle_option(self.contacts.models, self.rank, self.set_model),
            'c': lambda: cycle_option(COLOR_MODES, self.color_mode, self.set_coloring),
            'b': lambda: cycle_option(REPRESENTATIONS, self.representation, self.set_representation),
            'k': active_chain, 'v': lambda: self.set_visibility(self._active_chain, not self.visible[self._active_chain]),
            'd': lambda: change_opacity(-0.1), 'u': lambda: change_opacity(0.1),
            'l': lambda: cycle_option(CONTACT_LINE_MODES, self.contact_line_mode, self.set_contact_lines),
            'Home': self.full_view, 'End': self.close_up, 'r': self.reset_camera,
        }.items():
            set_key(key, action)
        self._status()

    def launch(self, backend='auto'):
        if backend not in ('auto', 'trame', 'native'):
            raise ValueError('Viewer backend must be auto, trame, or native.')
        if self.backend is not None:
            return self
        self.build()
        try:
            from IPython import get_ipython

            in_notebook = getattr(get_ipython(), 'kernel', None) is not None
            if backend == 'trame' or (backend == 'auto' and in_notebook):
                try:
                    from IPython.display import display

                    self._notebook_controls()
                    self.plotter.enable_surface_point_picking(callback=self._pick, use_picker=True,
                                                              show_point=False, show_message=False, tolerance=0.005)
                    self.widget = self.plotter.show(jupyter_backend='server', return_viewer=True, auto_close=False,
                                                   jupyter_kwargs={'width': '100%', 'height': f'{self.height}px',
                                                                   'add_menu': False})
                    display(self.panel, self.widget, self._inspection_widget)
                    self.backend = 'trame'
                    return self
                except Exception as exc:
                    selected = self.selection
                    self.close()
                    if backend == 'trame':
                        raise RuntimeError('Trame could not start. Check the kernel Trame packages or use native.') from exc
                    warn(f'Trame unavailable ({exc}). Opening the native complex viewer.', stacklevel=2)
                    self.selection = selected
                    self.build()
            self.backend = 'native'
            self._native_controls()
            self.plotter.enable_surface_point_picking(callback=self._pick, use_picker=True,
                                                      show_point=False, show_message=False, tolerance=0.005)
            self.plotter.show(jupyter_backend='none')
            self.close()
        except Exception:
            self.close()
            raise
        return self

    def close(self):
        """Release VTK actors, cached meshes, and any widgets owned by this viewer."""
        if hasattr(self.widget, 'close'):
            self.widget.close()
        for widget in self._widgets:
            widget.close()
        if self.panel is not None:
            self.panel.close()
        if self.plotter is not None:
            self.plotter.close()
        self.plotter = self.widget = self.panel = self.backend = None
        self._status_widget = self._native_status = self._selection_widget = None
        self._confidence_widget = self._inspection_widget = self._legend_widget = None
        self._report_state = None
        self._widgets.clear()
        self._overlay_actors.clear()
        self.chain_actors.clear()
        self.chain_meshes = {}
        self.highlight_actors.clear()
        self._mesh_cache.clear()
        self._atoms.clear()
        self.contact_mesh = None


def _save_structure_figure(viewer, path):
    # Keep text high contrast even for the light blue and yellow confidence swatches.
    entries = viewer._legend_entries()
    viewer.plotter.remove_legend()
    image = Image.fromarray(viewer.plotter.screenshot())
    draw = ImageDraw.Draw(image)
    size = max(9, round(min(image.height * 0.024, image.width * 0.032)))
    text_font = font(size)
    width = round(max(draw.textlength(label, font=text_font) for label, _ in entries))
    if width > image.width * 0.38:
        size = max(7, int(size * image.width * 0.38 / width))
        text_font = font(size)
        width = round(max(draw.textlength(label, font=text_font) for label, _ in entries))
    margin = max(4, size // 2)
    line_height = round(size * 1.35)
    right, top = image.width - margin, margin
    left = right - width - size - 3 * margin
    draw.rounded_rectangle((left, top, right, top + 2 * margin + line_height * len(entries)),
                           radius=margin, fill=viewer.background.int_rgb)
    for index, (label, color) in enumerate(entries):
        y = top + margin + index * line_height + line_height // 2
        draw.rectangle((left + margin, y - size // 4, left + margin + size, y + size // 4),
                       fill=pv.Color(color).int_rgb)
        draw.text((left + 2 * margin + size, y), label, font=text_font, fill=viewer.foreground, anchor='lm')
    image.save(path)


def export_structure_figures(contacts: ComplexContacts, model_rank: int, directory, *, target=None,
                             resolution=(2000, 1500), background='white', progress=False, settings=None):
    """Save matched-camera whole-complex views and an optional residue close-up as PNGs."""
    directory = Path(directory)
    viewer = ComplexViewer(contacts, model_rank, background=background, resolution=resolution, settings=settings)
    paths = []
    try:
        viewer.build(off_screen=True)
        for mode in tqdm(COLOR_MODES, desc='Rendering complex figures', unit='figure', disable=not progress):
            viewer.set_coloring(mode)
            path = directory / f'complex_{mode}.png'
            _save_structure_figure(viewer, path)
            paths.append(path)
        if target is not None:
            viewer.set_coloring('chain')
            viewer.select_residue(target)
            if viewer.highlight_actors:
                viewer.set_contact_lines('selected')
                viewer.close_up()
                path = directory / 'complex_target.png'
                _save_structure_figure(viewer, path)
                paths.append(path)
    finally:
        viewer.close()
    return paths
