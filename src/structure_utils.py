"""Verified metadata, affine sequence alignment, and proper rigid transforms.

Coordinates use row vectors: mobile_aligned = mobile @ R + t.
The saved 4x4 matrix uses the equivalent column-vector convention.
"""
import copy
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from Bio import Align
from Bio.Align import substitution_matrices
from Bio.PDB import PDBParser, PDBIO
from Bio.SeqUtils import seq1
from scipy.spatial.distance import pdist
from scripts.download import download


class VariantMappingError(ValueError):
    """Scientific checkpoint failure; diagnostic files remain available."""


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2), encoding='utf-8')


def load_protein(accession, path=None, cache_dir='structures'):
    cache = Path(cache_dir)
    metadata = json.loads((cache / f'{accession}_uniprot.json').read_text())
    model_records = json.loads((cache / f'{accession}_alphafold.json').read_text())
    source = Path(path or cache / f'{accession}.pdb')
    structure = PDBParser(QUIET=True).get_structure(accession, source)
    chains = list(structure[0])
    if len(chains) != 1:
        raise ValueError('Select a single-chain monomer file for this pipeline.')
    residues = [r for r in chains[0] if r.id[0] == ' ' and 'CA' in r]
    sequence = ''.join(seq1(r.resname) for r in residues)
    canonical = metadata['sequence']['value']
    if sequence != canonical or [r.id[1] for r in residues] != list(range(1, len(canonical)+1)):
        raise ValueError(f'{accession}: structure sequence/numbering differs from canonical UniProt. Review isoform or missing residues.')
    if any(r.id[2] != ' ' for r in residues):
        raise ValueError('Insertion codes require explicit numbering support.')
    return dict(accession=accession, metadata=metadata, models=model_records,
                structure=structure, residues=residues, sequence=sequence,
                ca=np.array([r['CA'].coord for r in residues], dtype=float),
                plddt=np.array([r['CA'].bfactor for r in residues]),
                source=str(source), sha256=hashlib.sha256(source.read_bytes()).hexdigest())


def sequence_map(human, worm, cfg):
    matrix = substitution_matrices.load('BLOSUM62')
    aligner = Align.PairwiseAligner(mode='global', substitution_matrix=matrix,
                                  open_gap_score=cfg.gap_open, extend_gap_score=cfg.gap_extend)
    alignments = aligner.align(human['sequence'], worm['sequence'])
    alignment = alignments[0]
    pairs = [(i, j) for i, j in zip(*alignment.indices) if i >= 0 and j >= 0]
    def variant_mapping(al):
        index = cfg.reference_index
        matches = [tuple(int(v) for v in pair) for pair in al.indices.T
                   if pair[index] == cfg.residue-1]
        return matches[0] if matches else None
    site = variant_mapping(alignment)
    # Require invariant local correspondence across all equal-score solutions.
    local_maps = set()
    examined = 0
    for candidate in alignments:
        local_maps.add(tuple(tuple(int(v) for v in p) for p in candidate.indices.T
                             if cfg.residue-16 <= p[cfg.reference_index] <= cfg.residue+14))
        examined += 1
        if len(local_maps) > 1:
            raise ValueError('Equal-score alignments disagree near the variant; review required.')
        if examined >= 10000:
            raise ValueError('Too many optimal alignments to establish unambiguous variant mapping.')
    if site is None or min(site) < 0:
        raise ValueError('Variant aligns to a gap; review required.')
    rows = []
    for i, j in pairs:
        a, b = human['sequence'][i], worm['sequence'][j]
        rows.append(dict(human_residue=i+1, human_aa=a, worm_residue=j+1, worm_aa=b,
                         identical=a == b, human_plddt=human['plddt'][i], worm_plddt=worm['plddt'][j]))
    table = pd.DataFrame(rows)
    n = len(pairs)
    stats = dict(human_length=len(human['sequence']), worm_length=len(worm['sequence']),
                 aligned_pairs=n, identity_percent=100*float(table.identical.mean()),
                 similarity_percent=100*sum(matrix[human['sequence'][i], worm['sequence'][j]] > 0 for i,j in pairs)/n,
                 human_coverage_percent=100*n/len(human['sequence']),
                 worm_coverage_percent=100*n/len(worm['sequence']),
                 alignment_columns=alignment.shape[1], optimal_alignments_examined=examined,
                 definitions='Identity: identical nongap pairs / all nongap pairs. Similarity: BLOSUM62 > 0 / nongap pairs. Per-protein coverage: nongap pairs / full sequence length.',
                 gap_open=cfg.gap_open, gap_extend=cfg.gap_extend)
    cols = [k for k, pair in enumerate(alignment.indices.T)
            if cfg.residue-16 <= pair[cfg.reference_index] <= cfg.residue+14]
    lo, hi = min(cols), max(cols)+1
    local = alignment[:, lo:hi]
    return alignment, table, site, stats, str(local)


def kabsch(fixed, mobile):
    xc, yc = fixed.mean(0), mobile.mean(0)
    u, _, vt = np.linalg.svd((mobile-yc).T @ (fixed-xc))
    correction = np.eye(3)
    correction[-1,-1] = np.linalg.det(u @ vt)
    rotation = u @ correction @ vt
    return rotation, xc-yc @ rotation


def rmsd(a, b):
    return float(np.sqrt(np.mean(np.sum((a-b)**2, axis=1))))


def superpose(human, worm, table, site, cfg):
    hi, wi = table.human_residue.to_numpy()-1, table.worm_residue.to_numpy()-1
    x, y = human['ca'][hi], worm['ca'][wi]
    eligible = (human['plddt'][hi] >= cfg.min_plddt) & (worm['plddt'][wi] >= cfg.min_plddt)
    if cfg.fit_ranges:
        eligible &= np.array([any(a <= n <= b for a,b in cfg.fit_ranges) for n in hi+1])
    mask = eligible.copy()
    if mask.sum() < 3:
        raise ValueError('Fewer than three eligible C-alpha pairs.')
    rotation, translation = kabsch(x[mask], y[mask])
    initial = rmsd(x[mask], y[mask] @ rotation + translation)
    converged = False
    for iteration in range(cfg.iterations):
        distances = np.linalg.norm(x-(y @ rotation+translation), axis=1)
        updated = mask & (distances <= cfg.max_distance)
        if updated.sum() < 3:
            raise ValueError('Outlier rejection leaves fewer than three pairs; adjust thresholds.')
        if np.array_equal(updated, mask):
            converged = True
            break
        mask = updated
        rotation, translation = kabsch(x[mask], y[mask])
    aligned = y @ rotation+translation
    full_mobile = worm['ca'] @ rotation+translation
    local_mask = np.ones(len(wi),dtype=bool) if site is None else (np.abs(wi-site[1]) <= 10)
    orthogonal = bool(np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-10))
    determinant = float(np.linalg.det(rotation))
    error = float(np.max(np.abs(pdist(worm['ca'][::10])-pdist(full_mobile[::10]))))
    assert orthogonal and np.isclose(determinant, 1) and error < 1e-8
    matrix = np.eye(4)
    matrix[:3,:3], matrix[:3,3] = rotation.T, translation
    assert np.allclose((np.c_[worm['ca'], np.ones(len(worm['ca']))] @ matrix.T)[:,:3], full_mobile)
    summary = dict(total_pairs=len(x), initial_pairs=int(eligible.sum()), initial_rmsd=initial,
                   refined_pairs=int(mask.sum()), retained_percent_initial=100*float(mask.sum()/eligible.sum()),
                   retained_percent_all=100*float(mask.mean()), refined_rmsd=rmsd(x[mask], aligned[mask]),
                   all_pairs_rmsd=rmsd(x, aligned), variant_ca_distance=(None if site is None else float(np.linalg.norm(human['ca'][site[0]]-full_mobile[site[1]]))),
                   local_rmsd_same_global_transform=rmsd(x[local_mask], aligned[local_mask]), local_pairs=int(local_mask.sum()),
                   local_window=('shared all-pairs transform; no target anchor' if site is None else 'model variant +/-10 residues; no independent local refit'),
                   min_plddt=cfg.min_plddt, outlier_threshold_A=cfg.max_distance,
                   max_iterations=cfg.iterations, iterations=iteration+1, converged=converged,
                   rotation_orthogonal=orthogonal, rotation_determinant=determinant,
                   max_sampled_distance_preservation_error_A=error,
                   transform_application_validated=True, fit_ranges=cfg.fit_ranges)
    table['distance_after_fit_A'] = np.linalg.norm(x-aligned, axis=1)
    table['fit_eligible'], table['fit_retained'] = eligible, mask
    return rotation, translation, matrix, summary


def analyze(cfg):
    download(cfg.accessions)
    proteins = [load_protein(a,p) for a,p in zip(cfg.accessions, cfg.local_paths)]
    for p, species, gene in zip(proteins, cfg.species, cfg.genes):
        meta = p['metadata']
        genes = [g.get('geneName', {}).get('value', '') for g in meta.get('genes', [])]
        if meta['organism']['scientificName'] != species or gene not in genes:
            raise ValueError(f'Identity validation failed: {p["accession"]}, {species}, {gene}')
    if proteins[cfg.reference_index]['sequence'][cfg.residue-1] != cfg.expected:
        raise ValueError('Reference residue is not the expected identity. STOP for review.')
    alignment, table, site, seqstats, local = sequence_map(*proteins, cfg)
    out = Path('output/analysis'); out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out/'residue_correspondence.csv', index=False)
    (out/'sequence_alignment.txt').write_text(str(alignment)+'\n\nLocal variant alignment:\n'+local)
    write_json(out/'sequence_summary.json', seqstats)
    variant = {k:dict(accession=p['accession'], residue=int(i+1), aa=p['sequence'][i], plddt=float(p['plddt'][i]))
               for k,p,i in zip(('human','worm'), proteins, site)}
    write_json(out/'variant_mapping.json', variant)
    write_json(out/'protein_metadata.json', [dict(accession=p['accession'], uniprot=p['metadata'], alphafold=p['models'],
               sha256=p['sha256'], source=p['source'], sequence_matches_canonical=True,
               isoform='UniProt canonical full-length precursor sequence; exact structure sequence verified',
               retrieved_or_validated_utc=datetime.now(timezone.utc).isoformat()) for p in proteins])
    mismatches = [f"{p['accession']} residue {i+1} is {p['sequence'][i]}, expected {cfg.expected}"
                  for p,i in zip(proteins, site) if p['sequence'][i] != cfg.expected]
    actual_correspondence = (site[0]+1, proteins[0]['sequence'][site[0]],
                             site[1]+1, proteins[1]['sequence'][site[1]])
    confirmed = cfg.confirmed_correspondence is not None and tuple(cfg.confirmed_correspondence) == actual_correspondence
    if mismatches and not confirmed:
        write_json(out/'checkpoint_status.json', dict(status='STOP: variant correspondence requires review',
                   reasons=mismatches, structural_alignment_performed=False, rendering_performed=False,
                   movie_rendering_performed=False))
        raise VariantMappingError('; '.join(mismatches)+'. STOP for review. See output/analysis/.')
    r,t,m, structural = superpose(*proteins, table, site, cfg)
    table.to_csv(out/'residue_correspondence.csv', index=False)
    (out/'sequence_alignment.txt').write_text(str(alignment)+'\n\nLocal variant alignment:\n'+local)
    write_json(out/'sequence_summary.json', seqstats)
    write_json(out/'structural_alignment.json', structural)
    write_json(out/'checkpoint_status.json', dict(status='Structural validation passed; static preview review pending',
               confirmed_correspondence=actual_correspondence, user_confirmed=confirmed,
               structural_alignment_performed=True, rendering_performed=False, movie_rendering_performed=False))
    write_json(out/'transformation.json', dict(convention='column vectors: aligned = matrix @ [x,y,z,1]', matrix=m.tolist()))
    variant = {k:dict(accession=p['accession'], residue=int(i+1), aa=p['sequence'][i], plddt=float(p['plddt'][i]))
               for k,p,i in zip(('human','worm'), proteins, site)}
    variant['ca_distance_A'] = structural['variant_ca_distance']
    write_json(out/'variant_mapping.json', variant)
    write_json(out/'protein_metadata.json', [dict(accession=p['accession'], uniprot=p['metadata'], alphafold=p['models'],
               sha256=p['sha256'], source=p['source'], sequence_matches_canonical=True,
               isoform='UniProt canonical full-length precursor sequence; exact structure sequence verified',
               retrieved_or_validated_utc=datetime.now(timezone.utc).isoformat()) for p in proteins])
    for index, p in enumerate(proteins):
        model = copy.deepcopy(p['structure'])
        if index == 1:
            for atom in model.get_atoms():
                atom.coord = atom.coord @ r+t
        io = PDBIO(); io.set_structure(model)
        io.save(str(out/f'{p["accession"]}_aligned.pdb'))
    return dict(proteins=proteins, table=table, site=site, sequence=seqstats,
                structural=structural, rotation=r, translation=t, matrix=m, local_alignment=local)
