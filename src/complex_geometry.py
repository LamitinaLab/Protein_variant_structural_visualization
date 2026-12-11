"""Chain-local display meshes with explicit residue ownership for VTK picking."""

from collections import defaultdict
from types import SimpleNamespace

from Bio.Data.PDBData import protein_letters_3to1
from Bio.PDB.SASA import ATOMIC_RADII
import biotite.structure as bst
import numpy as np
import pyvista as pv

from src.complex_contacts import is_heavy, residue_key
from src.config import Config
from src.rendering import residue_mesh, ribbon_segment
from src.surface_geometry import SurfaceAtoms, solvent_accessible_mesh, vertex_ownership


SURFACE_PROBE_ANGSTROM = 1.4
SURFACE_SPACING_ANGSTROM = 0.6
SURFACE_GRID_BUDGET_BYTES = 128 * 2**20
RIBBON_STYLE = Config()
RIBBON_SAMPLES = 8
RIBBON_SIDES = 16
ELEMENT_COLORS = {'N': '#2859D1', 'O': '#DB303C', 'S': '#F0B226', 'P': '#E78325'}
_THREE_LETTER = {letter: name for name, letter in protein_letters_3to1.items()}


def cartoon_mesh(atoms) -> pv.PolyData | None:
    """Reuse P-SEA and the project's ribbon primitive with Cα CIF pLDDT per residue."""
    by_residue = defaultdict(dict)
    for atom in atoms:
        by_residue[residue_key(atom.residue)][atom.name] = atom
    backbone = sorted((r for r in by_residue.values() if 'CA' in r),
                      key=lambda r: r['CA'].residue.sequence_position)
    if not backbone:
        return None
    alphas = [record['CA'] for record in backbone]
    coords = np.array([atom.coordinates for atom in alphas])
    positions = np.array([atom.residue.sequence_position for atom in alphas])
    label_ids = np.array([atom.residue.label_seq_id for atom in alphas])
    confidence = np.array([atom.cif_plddt for atom in alphas])
    vectors = np.array([np.subtract(r['O'].coordinates, r['C'].coordinates) if 'O' in r and 'C' in r
                        else (1., 0., 0.) for r in backbone])
    gaps = (np.diff(positions) != 1) | (np.linalg.norm(np.diff(coords, axis=0), axis=1) > 4.5)
    meshes = []
    for indices in np.split(np.arange(len(alphas)), np.flatnonzero(gaps) + 1):
        count = len(indices)
        segment = coords[indices]
        if count >= 3:
            ca = bst.AtomArray(count)
            ca.coord = segment
            ca.res_id = positions[indices]
            ca.res_name = np.array([_THREE_LETTER[alphas[i].residue.amino_acid] for i in indices])
            ca.atom_name = np.full(count, 'CA')
            sse = bst.annotate_sse(ca)
            if sse.dtype.kind in 'iu':
                sse = bst.PSeaElement.to_symbols(sse)
            mesh = ribbon_segment(segment, vectors[indices], np.asarray(sse).astype('U1'), RIBBON_STYLE,
                                  samples_per_interval=RIBBON_SAMPLES, ring_sides=RIBBON_SIDES)
            rings = (count - 1) * RIBBON_SAMPLES + 1
            if mesh.n_points != rings * RIBBON_SIDES:
                raise RuntimeError('Ribbon topology changed. Update the residue ownership mapping.')
            faces = mesh.regular_faces
            ring = (faces // RIBBON_SIDES).mean(axis=1)
            owners = indices[np.floor(ring / RIBBON_SAMPLES + 0.5).astype(int)]
        elif count == 2:
            mesh = pv.Line(*segment).tube(radius=RIBBON_STYLE.tube_radius).triangulate()
            offset = mesh.cell_centers().points - segment[0]
            nearest_second = (offset @ (segment[1] - segment[0])) > np.sum((segment[1] - segment[0])**2) / 2
            owners = indices[nearest_second.astype(int)]
        else:
            mesh = pv.Sphere(radius=RIBBON_STYLE.tube_radius, center=segment[0])
            owners = np.full(mesh.n_cells, indices[0])
        mesh.cell_data['label_seq_id'] = label_ids[owners]
        mesh.cell_data['cif_plddt'] = confidence[owners]
        meshes.append(mesh)
    return meshes[0] if len(meshes) == 1 else pv.merge(meshes, merge_points=False)


def surface_mesh(atoms, *, spacing=SURFACE_SPACING_ANGSTROM, progress=False) -> pv.PolyData | None:
    """Render an isolated chain's solvent-accessible boundary in the input coordinate frame."""
    heavy = [a for a in atoms if is_heavy(a)]
    if not heavy:
        return None
    elements = tuple(a.element.upper() for a in heavy)
    unknown = set(elements) - ATOMIC_RADII.keys()
    if unknown:
        raise ValueError(f'No explicit surface radius for elements {sorted(unknown)}.')
    records = SurfaceAtoms(np.array([a.coordinates for a in heavy]),
                           np.array([ATOMIC_RADII[element] for element in elements]),
                           np.array([a.residue.label_seq_id for a in heavy]),
                           tuple(a.name for a in heavy), elements, heavy[0].residue.label_chain)
    expanded = records.radii + SURFACE_PROBE_ANGSTROM
    mesh, _ = solvent_accessible_mesh(records.coordinates, expanded, spacing,
                                      SURFACE_GRID_BUDGET_BYTES, progress=progress)
    owners = vertex_ownership(mesh.cell_centers().points, records, expanded, spacing,
                              1e-6, progress=progress)
    mesh.cell_data['label_seq_id'] = records.residues[owners['atom_id']]
    mesh.cell_data['cif_plddt'] = np.array([a.cif_plddt for a in heavy])[owners['atom_id']]
    return mesh


def stick_mesh(atoms, *, carbon_color, atom_radius, stick_radius) -> pv.PolyData:
    """Display selected heavy atoms and intramolecular sticks using the shared drawing routine."""
    style = SimpleNamespace(sidechain_only=False, atom_radius=atom_radius, stick_radius=stick_radius)
    colors = {element: pv.Color(color).int_rgb for element, color in ELEMENT_COLORS.items()}
    carbon_rgb = pv.Color(carbon_color).int_rgb
    return residue_mesh([SimpleNamespace(element=a.element.upper(), name=a.name, coord=np.array(a.coordinates))
                         for a in atoms if is_heavy(a)], style,
                        atom_color=lambda atom: colors.get(atom.element, carbon_rgb))
