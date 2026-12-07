"""Optional interactive exploration of saved structural correspondence fits.

This module is presentation-only.  It loads the original structures and saved
rigid transforms; it never writes analysis files or changes atom coordinates.
The PyVista plotter is created only by :meth:`InteractiveProteinViewer.launch`
so importing this module is safe during automated notebook execution.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyvista as pv

from src.equivalence_figures import atom_mesh
from src.evidence import load_transform
from src.multisite_visualization import approved_local_fits, select_sites
from src.config import Config
from src.pipeline import load_inputs
from src.rendering import cartoon


class InteractiveProteinViewer:
    """Interactive view over one or more approved correspondence sites.

    ``approved_local`` keeps one saved transform per site.  Selecting another
    site always reapplies that transform to the original model mesh, never to
    a mesh transformed for a previous site.
    """

    def __init__(self, config, root, selected_sites="all", alignment="global",
                 mode="auto", backend="auto", resolution=(1200, 800),
                 labels=True):
        self.config = config
        self.root = Path(root)
        self.backend = backend
        self.resolution = tuple(resolution)
        self.labels_enabled = bool(labels)
        if alignment == "approved_local":
            # Resolve automatic mode from the number of selected sites first.
            # Movie selection still rejects approved_local outside sequential;
            # this exception is limited to the interactive viewer.
            selected, actual_mode, _ = select_sites(
                config, self.root, selected_sites, mode, "global")
            self.selected, self.mode, self.alignment = selected, actual_mode, alignment
        else:
            self.selected, self.mode, self.alignment = select_sites(
                config, self.root, selected_sites, mode, alignment)
        self.reports = self._reports()
        self.proteins = load_inputs(config, self.root, fetch=False)
        self.global_transform = self._matrix("global", self.selected[0])
        self.transforms = {}
        if alignment == "approved_local":
            # This verifies positional and exact structural-fit approvals.
            self.provenance = approved_local_fits(self.root, self.selected, self.reports)
            for site in self.selected:
                self.transforms[site] = self._matrix(
                    self.provenance[str(site)]["identifier"], site)
        else:
            self.provenance = {}
            for site in self.selected:
                self.transforms[site] = self._matrix(alignment, site)
        self.current_site = self.selected[0]
        self.current_transform = self.transforms[self.current_site]
        self.closeup = False
        self.visible = {"human": True, "model": True}
        self.opacity = {"human": 1.0, "model": 1.0}
        self.plotter = None
        self._actors = {}
        self._labels = []
        self._control_widgets = None

    def _reports(self):
        summary = json.loads((self.root / "analysis/summary.json").read_text())
        return {row["human_site"]: row for row in summary["sites"]}

    def _matrix(self, identifier, site):
        if identifier == "global":
            path = self.root / "analysis/global_transform.json"
            result = json.loads(path.read_text())
        else:
            result = load_transform(self.root, self.reports[site], identifier)
        matrix = np.asarray(result["matrix"], dtype=float)
        if matrix.shape != (4, 4) or not np.allclose(matrix[3], [0, 0, 0, 1]):
            raise ValueError(f"Invalid rigid transform for {identifier} at site {site}.")
        rotation = matrix[:3, :3]
        if (not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-7)
                or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-7)):
            raise ValueError(f"Non-rigid transform for {identifier} at site {site}.")
        return matrix

    def _active_transform(self):
        return self.current_transform

    def _model_point(self, point):
        return (self._active_transform() @ np.r_[point, 1.0])[:3]

    def _label_text(self, side, site):
        report = self.reports[site]
        if side == "human":
            prefix = self.config["human"].get("label_prefix") or self.config["human"].get("name") or "Human"
            return f"{prefix} {report['human_aa']}{site}"
        prefix = self.config["model"].get("label_prefix") or self.config["model"].get("name") or "Model"
        return f"{prefix} {report['model_aa']}{report['model_site']}"

    def _selected_sites(self):
        return [self.current_site] if self.closeup else self.selected

    def _update_labels(self):
        if self.plotter is None:
            return
        for actor in self._labels:
            self.plotter.remove_actor(actor)
        self._labels = []
        if not self.labels_enabled:
            return
        colors = self.config["rendering"]["highlight_colors"]
        for side, key in enumerate(("human", "model")):
            points = []
            anchors = []
            text = []
            for site in self._selected_sites():
                report = self.reports[site]
                position = site if side == 0 else report["model_site"]
                point = self.proteins[side]["ca"][position - 1]
                anchor = point if side == 0 else self._model_point(point)
                # Opposite offsets keep close human/model labels legible while
                # leader lines preserve their exact atom association.
                offset = np.array((-4.5, 0.0, 2.5) if side == 0 else (4.5, 0.0, 2.5))
                anchors.append(anchor)
                points.append(anchor + offset)
                text.append(self._label_text(key, site))
            if not points:
                continue
            labels = pv.PolyData(np.asarray(points, dtype=float))
            actor = self.plotter.add_point_labels(
                labels, text, font_size=14, text_color=colors[side],
                shape="rounded_rect", shape_color=self.config["rendering"]["background"],
                always_visible=True, name=f"interactive-labels-{key}")
            self._labels.append(actor)
            for anchor, point in zip(anchors, points):
                self._labels.append(self.plotter.add_mesh(
                    pv.Line(anchor, point), color=colors[side], line_width=2,
                    name=f"interactive-leader-{key}"))

    def _apply_state(self, camera=True):
        if self.plotter is None:
            return
        model_matrix = self._active_transform()
        for side, key in enumerate(("human", "model")):
            matrix = np.eye(4) if side == 0 else model_matrix
            actor = self._actors[(key, "cartoon")]
            actor.user_matrix = matrix
            actor.visibility = self.visible[key]
            actor.prop.opacity = self.opacity[key]
            for site in self.selected:
                for highlight in self._actors[(key, "highlight", site)]:
                    highlight.user_matrix = matrix
                    highlight.visibility = self.visible[key] and site in self._selected_sites()
                    highlight.prop.opacity = self.opacity[key]
        if camera:
            focus = self._focus_point()
            self.plotter.camera.focal_point = focus
            self.plotter.camera.position = focus + np.array([0.0, 0.0, 450.0])
            self.plotter.camera.parallel_scale = 11.0 if self.closeup else self._overview_scale()
            self.plotter.reset_camera_clipping_range()
        self._update_labels()
        self.plotter.render()

    def _focus_point(self):
        if not self.closeup:
            human = self.proteins[0]["ca"]
            model = self.proteins[1]["ca"] @ self._active_transform()[:3, :3].T + self._active_transform()[:3, 3]
            points = np.vstack((human, model))
            return (points.min(0) + points.max(0)) / 2
        site = self.current_site
        report = self.reports[site]
        human = self.proteins[0]["ca"][site - 1]
        model = self._model_point(self.proteins[1]["ca"][report["model_site"] - 1])
        return (human + model) / 2

    def _overview_scale(self):
        points = np.vstack((self.proteins[0]["ca"],
            self.proteins[1]["ca"] @ self._active_transform()[:3, :3].T + self._active_transform()[:3, 3]))
        extent = np.ptp(points, axis=0)
        return float(max(extent[1] / 0.75, extent[0] / 1.2, 20.0))

    def launch(self):
        """Open the interactive backend and clean up if construction fails."""
        try:
            return self._launch()
        except Exception:
            self.close()
            raise

    def _launch(self):
        """Open the interactive backend, falling back to a native PyVista window."""
        if self.plotter is not None:
            return self
        r = self.config["rendering"]
        # cartoon() uses the complete project Config, as in the movie/static
        # workflows. atom_mesh() separately receives only highlight settings.
        cartoon_cfg = Config(
            helix_width=r["helix_width"], strand_width=r["strand_width"])
        highlight_cfg = type("AtomConfig", (), dict(
            atom_radius=r["atom_radius"], ca_radius=r["ca_radius"], stick_radius=r["stick_radius"],
        ))()
        self.plotter = pv.Plotter(window_size=self.resolution, lighting="three lights")
        self.plotter.set_background(r["background"])
        self.plotter.enable_parallel_projection()
        self.plotter.enable_anti_aliasing("msaa", multi_samples=4)
        colors = r["protein_colors"]
        for side, key in enumerate(("human", "model")):
            mesh = cartoon(self.proteins[side], cartoon_cfg)[0]
            self._actors[(key, "cartoon")] = self.plotter.add_mesh(
                mesh, color=colors[side], opacity=self.opacity[key], smooth_shading=True,
                ambient=.38, specular=.25)
            for site in self.selected:
                position = site if side == 0 else self.reports[site]["model_site"]
                atoms, ca = atom_mesh(self.proteins[side]["residues"][position - 1], highlight_cfg)
                actors = []
                if atoms is not None:
                    actors.append(self.plotter.add_mesh(atoms, color=r["highlight_colors"][side], smooth_shading=True))
                actors.append(self.plotter.add_mesh(ca, color=r["highlight_colors"][side], smooth_shading=True))
                self._actors[(key, "highlight", site)] = actors
        self._apply_state()
        # Trame may start with a fresh camera after actors are registered.
        # Frame once from the completed actor set, then restore our intended
        # full-protein framing and clipping range.
        if hasattr(self.plotter, "reset_camera"):
            self.plotter.reset_camera()
            self._apply_state()
        requested = self.backend
        if requested in ("auto", "trame"):
            try:
                self.plotter.show(jupyter_backend="trame", auto_close=False)
                return self
            except Exception as exc:
                if requested == "trame":
                    raise RuntimeError(
                        "The requested Trame backend is unavailable. Install "
                        "it with `python -m pip install \"pyvista[jupyter]\"`, "
                        "or choose VIEWER_BACKEND='native'.") from exc
        self.plotter.show(auto_close=False, interactive=True)
        return self

    def close(self):
        """Close the plotter and release its VTK resources."""
        if self.plotter is not None:
            self.plotter.close()
            self.plotter = None
            self._actors.clear()
            self._labels = []
        if self._control_widgets is not None:
            self._control_widgets.close()
            self._control_widgets = None

    def select_site(self, site):
        if site not in self.selected:
            raise ValueError(f"Site {site} is not selected for this viewer.")
        self.current_site = site
        self.current_transform = self.transforms[site]
        self.closeup = True
        self._apply_state()
        return self

    def set_alignment(self, alignment):
        """Switch a single shared fit or an individually approved local fit."""
        # Re-run only the existing approval/selection checks; no scientific
        # analysis is recalculated and no transform is inferred here.
        if alignment == "approved_local" and self.mode == "single":
            select_sites(self.config, self.root, self.selected, "single", "global")
        else:
            select_sites(self.config, self.root, self.selected, self.mode, alignment)
        if alignment == "approved_local":
            if self.mode not in ("single", "sequential"):
                raise ValueError("approved_local requires single or sequential mode.")
            if self.mode == "single":
                select_sites(self.config, self.root, self.selected, "single", "global")
            self.provenance = approved_local_fits(self.root, self.selected, self.reports)
            self.transforms = {site: self._matrix(self.provenance[str(site)]["identifier"], site)
                               for site in self.selected}
        else:
            if alignment != "global" and len(self.selected) > 1:
                raise ValueError("Non-global alignment switching requires one selected site, or approved_local.")
            from src.evidence import load_transform
            self.transforms = {site: self._matrix(alignment, site) for site in self.selected}
        self.alignment = alignment
        self.current_transform = self.transforms[self.current_site]
        self._apply_state()
        return self

    def set_visibility(self, side, visible):
        if side not in self.visible:
            raise ValueError("side must be 'human' or 'model'.")
        self.visible[side] = bool(visible)
        self._apply_state(camera=False)
        return self

    def set_opacity(self, side, opacity):
        if side not in self.opacity or not 0 <= float(opacity) <= 1:
            raise ValueError("side must be human/model and opacity must be between 0 and 1.")
        self.opacity[side] = float(opacity)
        self._apply_state(camera=False)
        return self

    def set_labels(self, enabled):
        self.labels_enabled = bool(enabled)
        self._apply_state(camera=False)
        return self

    def set_view(self, view):
        if view not in ("full", "closeup"):
            raise ValueError("view must be 'full' or 'closeup'.")
        self.closeup = view == "closeup"
        self._apply_state()
        return self

    def reset_camera(self):
        self.closeup = False
        self._apply_state()
        return self

    def screenshot(self, path):
        if self.plotter is None:
            raise RuntimeError("Launch the viewer before exporting a screenshot.")
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        self.plotter.screenshot(str(destination), transparent_background=False)
        return destination

    def alignment_options(self):
        """Return alignments permitted by the current approvals and selection."""
        options = ["global"]
        if self.mode == "sequential" and len(self.selected) > 1:
            try:
                approved_local_fits(self.root, self.selected, self.reports)
            except (PermissionError, ValueError):
                pass
            else:
                options.append("approved_local")
            return options
        report = self.reports[self.current_site]
        if report.get("domain"):
            try:
                self._matrix("domain", self.current_site)
            except (ValueError, FileNotFoundError):
                pass
            else:
                options.append("domain")
        for source, rows in report.get("local_methods", {}).items():
            for row in rows:
                if row.get("valid"):
                    identifier=f"local:{source}:{row['window']}"
                    try:
                        self._matrix(identifier, self.current_site)
                    except (ValueError, FileNotFoundError):
                        continue
                    options.append(identifier)
        try:
            approved_local_fits(self.root, [self.current_site], self.reports)
        except (PermissionError, ValueError):
            pass
        else:
            options.append("approved_local")
        return list(dict.fromkeys(options))

    def control_panel(self):
        """Build an ipywidgets panel bound to this existing viewer instance."""
        try:
            import ipywidgets as widgets
            from IPython.display import display
        except ImportError as exc:
            raise RuntimeError(
                "Interactive controls require ipywidgets. Install it with "
                "python -m pip install ipywidgets, then rerun the viewer cell.") from exc
        human_name=self.config["human"].get("name", "Human")
        model_name=self.config["model"].get("name", "Model")
        sites=[(self._label_text("human", site), site) for site in self.selected]
        site_widget=widgets.Dropdown(options=sites, value=self.current_site, description="Residue")
        alignment_widget=widgets.Dropdown(options=self.alignment_options(), value=self.alignment,
                                           description="Alignment")
        human_visible=widgets.Checkbox(value=self.visible["human"], description=human_name)
        model_visible=widgets.Checkbox(value=self.visible["model"], description=model_name)
        human_opacity=widgets.FloatSlider(value=1., min=0., max=1., step=.05, description="Human opacity")
        model_opacity=widgets.FloatSlider(value=1., min=0., max=1., step=.05, description="Model opacity")
        labels=widgets.Checkbox(value=self.labels_enabled, description="Residue labels")
        full=widgets.Button(description="Full protein")
        closeup=widgets.Button(description="Close-up")
        reset=widgets.Button(description="Reset camera")
        screenshot_path=widgets.Text(value="interactive_viewer.png", description="PNG path")
        screenshot=widgets.Button(description="Screenshot")
        output=widgets.Output(layout=widgets.Layout(max_height="5em", overflow="auto"))

        def report_error(callback):
            def wrapped(change=None):
                try:
                    callback(change)
                except Exception as exc:
                    with output:
                        output.clear_output()
                        print(f"Viewer control error: {exc}")
            return wrapped
        site_widget.observe(report_error(lambda change:self.select_site(change["new"])), names="value")
        alignment_widget.observe(report_error(lambda change:self.set_alignment(change["new"])), names="value")
        human_visible.observe(report_error(lambda change:self.set_visibility("human", change["new"])), names="value")
        model_visible.observe(report_error(lambda change:self.set_visibility("model", change["new"])), names="value")
        human_opacity.observe(report_error(lambda change:self.set_opacity("human", change["new"])), names="value")
        model_opacity.observe(report_error(lambda change:self.set_opacity("model", change["new"])), names="value")
        labels.observe(report_error(lambda change:self.set_labels(change["new"])), names="value")
        full.on_click(report_error(lambda _:self.set_view("full")))
        closeup.on_click(report_error(lambda _:self.set_view("closeup")))
        reset.on_click(report_error(lambda _:self.reset_camera()))
        screenshot.on_click(report_error(lambda _:self.screenshot(screenshot_path.value)))
        panel=widgets.HBox([widgets.VBox([human_visible, model_visible, human_opacity,
            model_opacity, labels]), widgets.VBox([site_widget, alignment_widget,
            widgets.HBox([full, closeup, reset]), widgets.HBox([screenshot_path, screenshot]), output])])
        self._control_widgets=panel
        return panel


def launch_interactive_viewer(config, root, selected_sites="all", alignment="global",
                             backend="auto", mode="auto", labels=True):
    """Construct and launch a viewer for use from a notebook cell."""
    viewer = InteractiveProteinViewer(config, root, selected_sites, alignment, mode,
                                      backend=backend, labels=labels)
    return viewer.launch()
