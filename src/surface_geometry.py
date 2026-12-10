"""Solvent-accessible meshes and exposure for validated AlphaFold monomers."""

from dataclasses import dataclass
from math import ceil, prod

from Bio.PDB import ShrakeRupley
from Bio.PDB.DSSP import residue_max_acc
from Bio.PDB.SASA import ATOMIC_RADII
from Bio.SeqUtils import seq1
import numpy as np
import pandas as pd
import pyvista as pv
from scipy.spatial import cKDTree
from tqdm.auto import tqdm


@dataclass(frozen=True)
class SurfaceAtoms:
    coordinates: np.ndarray
    radii: np.ndarray
    residues: np.ndarray
    names: tuple[str, ...]
    elements: tuple[str, ...]
    chain: str


def model_atoms(protein: dict) -> SurfaceAtoms:
    """Order atom IDs by canonical position and atom name."""
    atoms = [atom for residue in protein['residues']
             for atom in sorted(residue, key=lambda atom: atom.name)]
    elements = tuple(atom.element for atom in atoms)
    unknown = set(elements) - ATOMIC_RADII.keys()
    if unknown:
        raise ValueError(f'No explicit Shrake–Rupley radius for elements {sorted(unknown)}.')
    xyz = np.array([atom.coord for atom in atoms], dtype=np.float64)
    if not np.isfinite(xyz).all():
        raise ValueError('Model coordinates must be finite.')
    return SurfaceAtoms(xyz, np.array([ATOMIC_RADII[element] for element in elements]),
                        np.array([atom.parent.id[1] for atom in atoms], dtype=np.int32),
                        tuple(atom.name for atom in atoms), elements,
                        protein['residues'][0].parent.id)


def residue_exposure(protein: dict, probe: float, samples: int, reference_samples: int,
                     low_confidence: float, progress: bool = True) -> tuple[pd.DataFrame, dict]:
    """Compute whole-model Shrake–Rupley once per sampling density."""
    residues = protein['residues']
    with tqdm(total=2, desc='Whole-monomer SASA passes', unit='pass', disable=not progress) as bar:
        ShrakeRupley(probe_radius=probe, n_points=samples).compute(protein['structure'][0], level='R')
        sasa = np.array([residue.sasa for residue in residues])
        bar.update()
        ShrakeRupley(probe_radius=probe, n_points=reference_samples).compute(
            protein['structure'][0], level='R')
        reference = np.array([residue.sasa for residue in residues])
        bar.update()
    plddt = protein['plddt']
    table = pd.DataFrame(dict(canonical_residue=[residue.id[1] for residue in residues],
                              amino_acid=[seq1(residue.resname) for residue in residues],
                              sasa_A2=sasa, rsa=sasa / [residue_max_acc['Wilke'][r.resname] for r in residues],
                              plddt=plddt, low_confidence=plddt < low_confidence))
    totals = dict(shrake_rupley_total_A2=float(sasa.sum()),
                  higher_sampling_total_A2=float(reference.sum()),
                  samples_per_atom=samples, reference_samples_per_atom=reference_samples,
                  rsa_scale='Wilke/Tien maximum ASA, unclipped fraction',
                  low_confidence_residues=int(table.low_confidence.sum()))
    return table, totals


def solvent_accessible_mesh(coordinates: np.ndarray, expanded_radii: np.ndarray, spacing: float,
                            max_grid_bytes: int, progress: bool = True) -> tuple[pv.PolyData, dict]:
    """Contour the union of probe-expanded atomic spheres in the original Å frame.

    Retain all boundary components, including sealed cavities. Shrake–Rupley
    also tests local occlusion without a bulk-solvent connectivity filter.
    """
    if (coordinates.ndim != 2 or coordinates.shape[1] != 3 or not len(coordinates)
            or expanded_radii.shape != (len(coordinates),) or not np.isfinite(coordinates).all()
            or not np.isfinite(expanded_radii).all() or (expanded_radii <= 0).any()
            or not np.isfinite(spacing) or spacing <= 0):
        raise ValueError('Expected finite 3D coordinates, positive expanded radii and positive grid spacing.')
    lower = (coordinates - expanded_radii[:, None]).min(axis=0)
    upper = (coordinates + expanded_radii[:, None]).max(axis=0)
    # Offset grid axes to reduce exact intersections at lattice vertices.
    origin = lower - spacing * np.array([2.23, 2.37, 2.41])
    shape = tuple(ceil((bound - start) / spacing) + 3 for bound, start in zip(upper, origin))
    grid_bytes = prod(shape) * np.dtype(np.float32).itemsize
    # One dense field and one upper bound for the largest atom-local work array.
    padding = 2 * spacing
    max_patch_axis = 2 * ceil((float(expanded_radii.max()) + padding) / spacing) + 3
    patch_shape = tuple(min(n, max_patch_axis) for n in shape)
    patch_bytes = 4 * (prod(patch_shape) + prod(patch_shape[:2]) + sum(patch_shape))
    axes_bytes = 8 * sum(shape)
    estimated_bytes = grid_bytes + patch_bytes + axes_bytes
    if estimated_bytes > max_grid_bytes:
        raise MemoryError(f'Grid {shape} requires about {estimated_bytes / 2**20:.1f} MiB for the '
                          f'field and local patch, above the {max_grid_bytes / 2**20:.1f} MiB limit. '
                          'Increase spacing or choose a higher grid budget in a new run.')

    field = np.full(shape, padding, dtype=np.float32, order='F')
    axes = [origin[i] + spacing * np.arange(n) for i, n in enumerate(shape)]
    grid_shape = np.array(shape)
    for center, radius in tqdm(zip(coordinates, expanded_radii), total=len(coordinates),
                               desc='Rasterizing expanded atoms', unit='atom', disable=not progress):
        start = np.maximum(0, np.floor((center - radius - padding - origin) / spacing).astype(int))
        end = np.minimum(grid_shape, np.ceil((center + radius + padding - origin) / spacing).astype(int) + 1)
        block = tuple(slice(a, b) for a, b in zip(start, end))
        dx, dy, dz = [np.square((axis[cut] - value).astype(np.float32))
                      for axis, cut, value in zip(axes, block, center)]
        distance = dx[:, None, None] + dy[None, :, None] + dz[None, None, :]
        np.sqrt(distance, out=distance)
        distance -= np.float32(radius)
        np.minimum(field[block], distance, out=field[block])

    # Flying Edges point normals follow the negative gradient. Set the field
    # positive inside so normals point into the solvent, including in cavities.
    np.negative(field, out=field)
    grid = pv.ImageData(dimensions=shape, spacing=(spacing,) * 3, origin=origin)
    grid.point_data['interior_field'] = field.ravel(order='F')
    mesh = grid.contour([0.0], scalars='interior_field', method='flying_edges',
                        compute_normals=True, compute_scalars=False)
    if not mesh.n_cells:
        raise ValueError('No solvent-accessible triangles. Use a finer grid.')
    return mesh, dict(grid_shape=list(shape), origin_A=origin.tolist(), spacing_A=spacing,
                      grid_field_bytes=grid_bytes, max_local_patch_bytes=patch_bytes, grid_axes_bytes=axes_bytes,
                      estimated_grid_working_bytes=estimated_bytes)


def vertex_ownership(vertices: np.ndarray, atoms: SurfaceAtoms, expanded_radii: np.ndarray,
                     spacing: float, tie_tolerance: float, progress: bool = True) -> dict:
    """Use the minimum signed sphere distance, with deterministic near-tie ownership."""
    tree = cKDTree(atoms.coordinates)
    batch_size = 4096
    count = len(vertices)
    owners = np.empty(count, dtype=np.int32)
    ties = np.empty(count, dtype=np.int32)
    residue_ties = np.empty(count, dtype=bool)
    residuals = np.empty(count, dtype=np.float32)
    reach = float(expanded_radii.max()) + 2 * spacing + tie_tolerance
    for start in tqdm(range(0, count, batch_size), desc='Mapping surface vertices',
                      unit='batch', disable=not progress):
        points = vertices[start:start + batch_size]
        candidates = tree.query_ball_point(points, reach)
        lengths = np.fromiter(map(len, candidates), dtype=np.int32, count=len(points))
        if (lengths == 0).any():
            raise ValueError('A surface vertex has no plausible contributing atom.')
        offsets = np.r_[0, np.cumsum(lengths)[:-1]]
        point_ids = np.repeat(np.arange(len(points)), lengths)
        indices = np.concatenate(candidates).astype(np.int32, copy=False)
        distances = np.linalg.norm(points[point_ids] - atoms.coordinates[indices], axis=1) - expanded_radii[indices]
        best = np.minimum.reduceat(distances, offsets)
        near = distances <= best[point_ids] + tie_tolerance + 1e-9
        selected = np.minimum.reduceat(np.where(near, indices, len(atoms.names)), offsets)
        stop = start + len(points)
        owners[start:stop] = selected
        ties[start:stop] = np.add.reduceat(near.astype(np.int32), offsets)
        residue_ties[start:stop] = np.logical_or.reduceat(
            near & (atoms.residues[indices] != atoms.residues[selected[point_ids]]), offsets)
        residuals[start:stop] = best
    return dict(atom_id=owners, canonical_residue=atoms.residues[owners], atom_candidate_count=ties,
                ambiguous_residue=residue_ties, sphere_residual_A=residuals)
