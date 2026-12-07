"""Regression checks for the notebook's static Section 5c display path."""
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _section_5c_source():
    notebook = json.loads((ROOT / "protein_variant_visualization.ipynb").read_text(encoding="utf-8"))
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "markdown" and "5c. Select approved sites" in "".join(cell["source"]):
            return "".join(notebook["cells"][index + 1]["source"])
    raise AssertionError("Section 5c cell is missing")


def test_section_5c_displays_pngs_once_and_keeps_embedded_preview():
    source = _section_5c_source()

    assert "for figure_path in preview_outputs['figures']" in source
    assert "Image(filename=str(figure_path))" in source
    assert source.count("Image(filename=str(figure_path))") == 1
    assert "display(Video(filename=preview_outputs['preview']['path'], embed=True))" in source
    assert "display(preview_outputs['preview'])" not in source


def test_static_multisite_scene_does_not_call_plotter_show():
    static_sources = (
        ROOT / "src/equivalence_figures.py",
        ROOT / "src/final_view_options.py",
        ROOT / "src/multisite_visualization.py",
        ROOT / "src/refined_animation.py",
        ROOT / "src/rendering.py",
    )
    for path in static_sources:
        source = path.read_text(encoding="utf-8")
        assert ".show(" not in source
        assert ".render()" in source
