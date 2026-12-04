"""Editable defaults; all paths are relative to the project root."""
from dataclasses import dataclass


@dataclass
class Config:
    accessions: tuple = ('Q8TCS8', 'Q965N3')
    names: tuple = ('Human PNPT1', 'C. elegans PNPT-1')
    species: tuple = ('Homo sapiens', 'Caenorhabditis elegans')
    genes: tuple = ('PNPT1', 'pnpt-1')
    local_paths: tuple = (None, None)
    reference_index: int = 1
    residue: int = 615
    expected: str = 'E'
    # Explicitly reviewed cross-species difference; other mappings still stop.
    confirmed_correspondence: object = (642, 'V', 615, 'E')
    variant_type: str = 'deletion'
    gap_open: float = -10.0
    gap_extend: float = -0.5
    min_plddt: float = 70.0
    max_distance: float = 3.0
    iterations: int = 20
    # Inclusive ranges in human/reference-structure numbering; None = all.
    fit_ranges: object = None
    colors: tuple = ('#387FD9', '#E58B35')
    highlight: str = '#F3E329'
    secondary_highlight: object = None
    highlight_both: bool = True
    sidechain_only: bool = False
    background: str = '#101820'
    text_color: str = '#F1F4F7'
    helix_width: float = 1.8
    strand_width: float = 1.5
    ribbon_thickness: float = 0.28
    tube_radius: float = 0.32
    atom_radius: float = 0.55
    stick_radius: float = 0.16
    opacity: float = 0.88
    close_opacity: float = 0.55
    font_size: int = 24
    specular: float = 0.3
    ambient: float = 0.3
    camera_direction: tuple = (0.0, 0.0, 1.0)
    camera_up: tuple = (0.0, 1.0, 0.0)
    initial_orientation: tuple = (0.0, 0.0, 0.0)
    rotation_axis: tuple = (0.0, 1.0, 0.0)
    rotation_degrees_per_second: float = 12.0
    rotation_direction: float = 1.0
    separation: object = None
    phases: tuple = (7.0, 5.0, 5.0, 8.0)
    highlight_seconds: float = 2.0
    final_zoom: float = 0.32
    focal_point: object = None
    final_hold: float = 1.0
    preview_approved: bool = False
    final_approved: bool = False
    resolution: tuple = (1920, 1080)
    fps: int = 30
    filename: str = 'PNPT1_E615del.mp4'
    preview_filename: str = 'PNPT1_E615del_preview.mp4'

    @property
    def duration(self):
        return sum(self.phases)
