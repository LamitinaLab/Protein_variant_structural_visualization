"""Independent variant-site analysis. New outputs only; original data unchanged.

All arrays use zero-based indices internally. CSV numbering is one-based.
All fits move worm onto human using row vectors: worm @ R + t.
Local fits exclude targets and use no outlier rejection. Candidate sites are
evaluated under common transforms, never fitted separately to minimize distance.
"""
from dataclasses import dataclass, asdict
from pathlib import Path
from collections import Counter
import hashlib
import json
import numpy as np
import pandas as pd
from Bio import Align
from Bio.Align import substitution_matrices
from Bio.PDB.vectors import calc_dihedral
from scipy.spatial.distance import pdist
from tmtools import tm_align
import tmtools
from src.config import Config
from src.structure_utils import load_protein, sequence_map, superpose, kabsch, rmsd, write_json
from src.rendering import secondary_structure


@dataclass
class EquivalenceConfig:
    accessions: tuple = ('Q8TCS8','Q965N3')
    human_site: int = 642
    worm_site: int = 615
    human_expected: str = 'V'
    worm_expected: str = 'E'
    candidates: tuple = (595,635)
    structural_alternative: object = None
    matrices: tuple = ('BLOSUM45','BLOSUM62','BLOSUM80')
    gap_settings: tuple = ((-8.,-.5),(-10.,-.5),(-11.,-1.),(-12.,-1.),(-14.,-1.),(-16.,-2.))
    windows: tuple = (5,10,15,20)
    spatial_radii: tuple = (8.,12.,15.)
    # Human UniProt KH domain; worm independent InterPro KH type-1 superfamily.
    human_domain: tuple = (605,664)
    worm_domain: tuple = (574,642)
    human_superfamily: tuple = (593,683)
    human_pfam: tuple = (608,665)
    outdir: str = 'output/analysis/equivalence_v2'
    local_radius: float = 12.
    full_opacity_radius: float = 8.
    fade_radius: float = 15.
    distant_opacity: float = .05
    human_highlight: str = '#26E6FF'
    worm_highlight: str = '#F3E329'
    alternative_highlight: str = '#FF66CC'
    representation: str = 'complete'
    ca_radius: float = .75
    atom_radius: float = .43
    stick_radius: float = .13


def preserve_manifest(cfg):
    out=Path(cfg.outdir); out.mkdir(parents=True,exist_ok=True)
    path=out/'preserved_originals.json'
    if not path.exists():
        originals=list(Path('output/previews').glob('*.png'))+list(Path('output/movies').glob('*.mp4'))
        originals+=list(Path('structures').glob('*'))
        write_json(path,{p.as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in originals if p.is_file()})


def verify_preserved(cfg):
    manifest=json.loads((Path(cfg.outdir)/'preserved_originals.json').read_text())
    from src.preservation import recorded_relative_path
    changed=[p for p,digest in manifest.items() if hashlib.sha256(recorded_relative_path(p).read_bytes()).hexdigest()!=digest]
    if changed: raise AssertionError(f'Original artifact changed: {changed}')
    return len(manifest)


def columns_from_strings(hseq,wseq):
    hi=wi=-1; columns=[]
    for a,b in zip(hseq,wseq):
        if a!='-': hi+=1
        if b!='-': wi+=1
        columns.append((hi if a!='-' else -1,wi if b!='-' else -1))
    return np.array(columns,dtype=int)


def make_aligner(matrix='BLOSUM62',go=-10.,ge=-.5):
    return Align.PairwiseAligner(mode='global',substitution_matrix=substitution_matrices.load(matrix),
                               open_gap_score=go,extend_gap_score=ge)


def local_alignment_text(columns,proteins,site,window=25,worm_site=615):
    h,w=proteins
    chosen=[(i,j) for i,j in columns if site-window-1<=i<=site+window-1 or
            (i==-1 and j>=0 and abs(j-(worm_site-1))<=window)]
    hs=''.join(h['sequence'][i] if i>=0 else '-' for i,j in chosen)
    ws=''.join(w['sequence'][j] if j>=0 else '-' for i,j in chosen)
    matrix=substitution_matrices.load('BLOSUM62')
    marks=''.join(' ' if '-' in (a,b) else '|' if a==b else ':' if matrix[a,b]>0 else '.' for a,b in zip(hs,ws))
    return chosen,hs,marks,ws


def sequence_sensitivity(proteins,cfg):
    h,w=proteins; rows=[]
    for matrix in cfg.matrices:
        for go,ge in cfg.gap_settings:
            aligner=make_aligner(matrix,go,ge); alignments=aligner.align(h['sequence'],w['sequence'])
            first=alignments[0]; pairs=first.indices.T; paired=pairs[(pairs>=0).all(1)]
            mappings=Counter(); local_registers=set(); examined=0; truncated=False
            for al in alignments:
                cols=al.indices.T
                hit=cols[cols[:,0]==cfg.human_site-1][0,1]
                mappings[int(hit+1) if hit>=0 else 0]+=1
                local_registers.add(tuple(tuple(map(int,p)) for p in cols if cfg.human_site-26<=p[0]<=cfg.human_site+24))
                examined+=1
                if examined>=1000:
                    truncated=True; break
            first_mapping=int(pairs[pairs[:,0]==cfg.human_site-1][0,1])+1
            rows.append(dict(matrix=matrix,gap_open=go,gap_extend=ge,score=float(first.score),
                         sequence_identity_percent=100*sum(h['sequence'][i]==w['sequence'][j] for i,j in paired)/len(paired),
                         human_coverage_percent=100*len(paired)/len(h['sequence']),
                         worm_coverage_percent=100*len(paired)/len(w['sequence']),aligned_pairs=len(paired),
                         worm_at_human_site=first_mapping,worm_aa=w['sequence'][first_mapping-1] if first_mapping else '-',
                         optimal_mapping_set=';'.join(map(str,sorted(mappings))),optimal_alignments_examined=examined,
                         optimal_enumeration_truncated=truncated,local_optimal_registers=len(local_registers)))
    table=pd.DataFrame(rows); table.to_csv(Path(cfg.outdir)/'sequence_alignment_sensitivity.csv',index=False)
    # Exact optimal global scores conditional on V642 aligning to each candidate.
    # The forced anchor splits affine-gap paths into independent prefix/suffix paths.
    hsite=cfg.human_site-1; forced=[]; aligner=make_aligner()
    optimum=float(aligner.score(h['sequence'],w['sequence']))
    matrix=aligner.substitution_matrix
    for number in range(cfg.candidates[0],cfg.candidates[1]+1):
        j=number-1
        score=(aligner.score(h['sequence'][:hsite],w['sequence'][:j])+matrix[h['sequence'][hsite],w['sequence'][j]]+
               aligner.score(h['sequence'][hsite+1:],w['sequence'][j+1:]))
        forced.append(dict(worm_residue=number,aa=w['sequence'][j],constrained_global_score=float(score),
                           loss_from_unconstrained_optimum=float(optimum-score)))
    forced=pd.DataFrame(forced); forced.to_csv(Path(cfg.outdir)/'alternative_register_scores.csv',index=False)
    return table,forced


def tm_alignment(proteins,cfg):
    h,w=proteins
    # No user alignment, no sequence-derived anchors. TM-align derives correspondence.
    result=tm_align(w['ca'],h['ca'],w['sequence'],h['sequence'])
    columns=columns_from_strings(result.seqyA,result.seqxA)
    pairs=columns[(columns>=0).all(1)]
    rotation,translation=np.array(result.u).T,np.array(result.t)
    actual=rmsd(h['ca'][pairs[:,0]],w['ca'][pairs[:,1]]@rotation+translation)
    ls_r,ls_t=kabsch(h['ca'][pairs[:,0]],w['ca'][pairs[:,1]])
    ls_rmsd=rmsd(h['ca'][pairs[:,0]],w['ca'][pairs[:,1]]@ls_r+ls_t)
    hit=columns[columns[:,0]==cfg.human_site-1][0,1]
    rows=[]
    for index,(i,j) in enumerate(columns):
        rows.append(dict(column=index+1,human_residue=int(i+1) if i>=0 else None,
                     worm_residue=int(j+1) if j>=0 else None,human_aa=h['sequence'][i] if i>=0 else '-',
                     worm_aa=w['sequence'][j] if j>=0 else '-',
                     ca_distance_A=float(np.linalg.norm(h['ca'][i]-(w['ca'][j]@rotation+translation))) if min(i,j)>=0 else None,
                     tm_marker=result.seqM[index]))
    pd.DataFrame(rows).to_csv(Path(cfg.outdir)/'independent_structural_correspondence.csv',index=False)
    stats=dict(method='TM-align; no supplied sequence alignment',tmtools_version=tmtools.__version__,
               input_order='worm mobile chain1, human fixed chain2',tm_score_human=float(result.tm_norm_chain2),
               tm_score_worm=float(result.tm_norm_chain1),native_reported_rmsd=float(result.rmsd),
               recomputed_rmsd_all_returned_pairs=actual,aligned_pairs=len(pairs),
               least_squares_rmsd_same_returned_pairs=ls_rmsd,
               human_coverage_percent=100*len(pairs)/len(h['sequence']),worm_coverage_percent=100*len(pairs)/len(w['sequence']),
               sequence_identity_percent=100*sum(h['sequence'][i]==w['sequence'][j] for i,j in pairs)/len(pairs),
               worm_at_human_site=int(hit+1) if hit>=0 else None,worm_aa=w['sequence'][hit] if hit>=0 else '-',
               human_site_aligned_to_gap=bool(hit<0),independently_identifies_E615=bool(hit==cfg.worm_site-1),
               rmsd_note='Native RMSD is reproduced by least-squares fitting returned pairs. The returned TM-score transform is not the least-squares transform; its all-pair RMSD is reported separately.')
    write_json(Path(cfg.outdir)/'independent_structural_summary.json',stats)
    (Path(cfg.outdir)/'independent_alignment.txt').write_text(result.seqyA+'\n'+result.seqM+'\n'+result.seqxA)
    return dict(rotation=rotation,translation=translation,pairs=pairs,columns=columns,stats=stats)


def independent_domain_alignment(proteins,cfg):
    """Derive correspondence anew from annotated domain coordinates, no sequence anchors."""
    h,w=proteins; ha,hb=cfg.human_domain;wa,wb=cfg.worm_domain
    result=tm_align(w['ca'][wa-1:wb],h['ca'][ha-1:hb],w['sequence'][wa-1:wb],h['sequence'][ha-1:hb])
    columns=columns_from_strings(result.seqyA,result.seqxA)
    columns[:,0]=np.where(columns[:,0]>=0,columns[:,0]+ha-1,-1)
    columns[:,1]=np.where(columns[:,1]>=0,columns[:,1]+wa-1,-1)
    pairs=columns[(columns>=0).all(1)]
    mapped=int(columns[columns[:,0]==cfg.human_site-1][0,1])+1
    summary=dict(method='Independent domain TM-align; no supplied correspondence',human_bounds=cfg.human_domain,
        worm_bounds=cfg.worm_domain,human_tm_score=float(result.tm_norm_chain2),worm_tm_score=float(result.tm_norm_chain1),
        native_rmsd=float(result.rmsd),matched_pairs=len(pairs),worm_at_human_site=mapped,
        sequence_identity_percent=100*sum(h['sequence'][i]==w['sequence'][j] for i,j in pairs)/len(pairs),
        caveat='Domain-only normalized TM-scores are not directly comparable with full-length TM-scores. Target excluded from downstream fitting, not from correspondence derivation.')
    write_json(Path(cfg.outdir)/'independent_domain_TM_summary.json',summary)
    pd.DataFrame([dict(human_residue=int(i+1) if i>=0 else None,worm_residue=int(j+1) if j>=0 else None)
                  for i,j in columns]).to_csv(Path(cfg.outdir)/'independent_domain_correspondence.csv',index=False)
    return dict(columns=columns,pairs=pairs,stats=summary)


def rigid_validation(rotation,translation,coords):
    moved=coords@rotation+translation
    error=float(np.max(np.abs(pdist(coords[::8])-pdist(moved[::8]))))
    info=dict(rotation_orthogonality_max_error=float(np.max(np.abs(rotation.T@rotation-np.eye(3)))),
              rotation_determinant=float(np.linalg.det(rotation)),sampled_distance_error_A=error)
    if info['rotation_orthogonality_max_error']>1e-8 or abs(info['rotation_determinant']-1)>1e-8 or error>1e-8:
        raise AssertionError('Non-rigid or reflected transform')
    return info


def fit_record(name,pairs,proteins,cfg,atoms=('CA',),rotation=None,translation=None,description='',exclude=0,independent=False):
    h,w=proteins; pairs=np.array(pairs,dtype=int)
    initial=len(pairs)
    supports_target=bool(any(i==cfg.human_site-1 and j==cfg.worm_site-1 for i,j in pairs))
    if exclude>=0:
        # Exclude human target +/-guard, E615 +/-guard and independent D616 +/-guard.
        mask=(np.abs(pairs[:,0]-(cfg.human_site-1))>exclude)&(np.abs(pairs[:,1]-(cfg.worm_site-1))>exclude)
        if cfg.structural_alternative is not None:
            mask&=np.abs(pairs[:,1]-(cfg.structural_alternative-1))>exclude
        pairs=pairs[mask]
    fixed=[]; mobile=[]; atom_rows=[]
    for i,j in pairs:
        for atom in atoms:
            if atom in h['residues'][i] and atom in w['residues'][j]:
                fixed.append(h['residues'][i][atom].coord);mobile.append(w['residues'][j][atom].coord)
                atom_rows.append(dict(human_residue=int(i+1),worm_residue=int(j+1),atom=atom))
    fixed=np.array(fixed,dtype=float);mobile=np.array(mobile,dtype=float)
    if len(fixed)<3: raise ValueError(f'{name}: fewer than three fitting atoms')
    if rotation is None: rotation,translation=kabsch(fixed,mobile)
    validation=rigid_validation(rotation,translation,w['ca'])
    fit_rmsd=rmsd(fixed,mobile@rotation+translation)
    distances=np.linalg.norm(w['ca']@rotation+translation-h['ca'][cfg.human_site-1],axis=1)
    record=dict(method=name,matched_residues_before_exclusion=initial,fitted_residues=len(pairs),
                fitted_atoms=len(fixed),rmsd_A=fit_rmsd,variant_ca_distance_A=float(distances[cfg.worm_site-1]),
                atoms=','.join(atoms),excluded_guard=exclude,outliers_removed=0,
                correspondence='independent_TM_align' if independent else 'sequence_BLOSUM62',
                independently_supports_E615=bool(independent and supports_target),
                description=description,**validation)
    matrix=np.eye(4);matrix[:3,:3]=rotation.T;matrix[:3,3]=translation
    out=Path(cfg.outdir)/'transforms';out.mkdir(exist_ok=True)
    write_json(out/f'{name}.json',dict(matrix=matrix.tolist(),convention='column vectors; mobile worm onto fixed human',
              fit=record,fit_atoms=atom_rows))
    pd.DataFrame(atom_rows).to_csv(out/f'{name}_fit_atoms.csv',index=False)
    return dict(record=record,rotation=rotation,translation=translation,pairs=pairs,distances=distances)


def backbone_angles(protein,index):
    residues=protein['residues']; r=residues[index]; phi=psi=np.nan
    if index>0 and all(a in r for a in ('N','CA','C')) and 'C' in residues[index-1]:
        phi=float(np.rad2deg(calc_dihedral(residues[index-1]['C'].get_vector(),r['N'].get_vector(),r['CA'].get_vector(),r['C'].get_vector())))
    if index+1<len(residues) and all(a in r for a in ('N','CA','C')) and 'N' in residues[index+1]:
        psi=float(np.rad2deg(calc_dihedral(r['N'].get_vector(),r['CA'].get_vector(),r['C'].get_vector(),residues[index+1]['N'].get_vector())))
    return phi,psi


def compare_methods(proteins,table,tm,cfg):
    h,w=proteins
    seqpairs=table[['human_residue','worm_residue']].to_numpy(dtype=int)-1
    r,t,_,summary=superpose(h,w,table.copy(),(cfg.human_site-1,cfg.worm_site-1),Config())
    keep=(h['plddt'][seqpairs[:,0]]>=70)&(w['plddt'][seqpairs[:,1]]>=70)
    keep&=np.linalg.norm(h['ca'][seqpairs[:,0]]-(w['ca'][seqpairs[:,1]]@r+t),axis=1)<=3
    # Reproduce the actual retained mask from the algorithm, not a later recomputation.
    oldtable=table.copy();superpose(h,w,oldtable,(cfg.human_site-1,cfg.worm_site-1),Config())
    globalfit=fit_record('global_sequence_refined',seqpairs[oldtable.fit_retained],proteins,cfg,
                         rotation=r,translation=t,exclude=-1,description='Original pLDDT >=70, iterative 3 A rejection')
    globalfit['record'].update(initial_pairs=summary['initial_pairs'],outliers_removed=summary['initial_pairs']-summary['refined_pairs'],
                              all_sequence_pairs_rmsd_A=summary['all_pairs_rmsd'])
    fits={'global_sequence_refined':globalfit}
    fits['global_TM_align']=fit_record('global_TM_align',tm['pairs'],proteins,cfg,rotation=tm['rotation'],
                  translation=tm['translation'],exclude=-1,independent=True,description='Original coordinates; no supplied alignment; RMSD recomputed over returned pairs')
    for correspondence,pairs in [('sequence',seqpairs),('TM',tm['pairs'])]:
        domain=(pairs[:,0]+1>=cfg.human_domain[0])&(pairs[:,0]+1<=cfg.human_domain[1])
        domain&=(pairs[:,1]+1>=cfg.worm_domain[0])&(pairs[:,1]+1<=cfg.worm_domain[1])
        name=f'domain_{correspondence}'
        fits[name]=fit_record(name,pairs[domain],proteins,cfg,exclude=0,independent=correspondence=='TM',
                    description=f'KH: human {cfg.human_domain}, worm {cfg.worm_domain}; targets excluded')
        fits[name]['record']['human_domain_coverage_percent']=100*len(fits[name]['pairs'])/(cfg.human_domain[1]-cfg.human_domain[0]+1)
        fits[name]['record']['worm_domain_coverage_percent']=100*len(fits[name]['pairs'])/(cfg.worm_domain[1]-cfg.worm_domain[0]+1)
        for window in cfg.windows:
            selected=pairs[np.abs(pairs[:,0]-(cfg.human_site-1))<=window]
            for guard in (0,2):
                for atoms,label in [(('CA',),'CA'),(('N','CA','C'),'N_CA_C')]:
                    name=f'local_{window}_guard{guard}_{label}_{correspondence}'
                    fits[name]=fit_record(name,selected,proteins,cfg,atoms=atoms,exclude=guard,
                        independent=correspondence=='TM',description=f'Human V642 +/-{window}, guard +/-{guard}; no rejection')
        for radius in cfg.spatial_radii:
            selected=pairs[np.linalg.norm(h['ca'][pairs[:,0]]-h['ca'][cfg.human_site-1],axis=1)<=radius]
            for guard in (0,2):
                name=f'spatial_{radius:g}_guard{guard}_{correspondence}'
                if len(selected)<4: continue
                fits[name]=fit_record(name,selected,proteins,cfg,exclude=guard,independent=correspondence=='TM',
                        description=f'Human CA sphere radius {radius} A; includes nonadjacent residues; no rejection')
    for bounds,label in [(cfg.human_superfamily,'superfamily'),(cfg.human_pfam,'pfam')]:
        selected=seqpairs[(seqpairs[:,0]+1>=bounds[0])&(seqpairs[:,0]+1<=bounds[1])&
                          (seqpairs[:,1]+1>=cfg.worm_domain[0])&(seqpairs[:,1]+1<=cfg.worm_domain[1])]
        name=f'domain_sequence_{label}'
        fits[name]=fit_record(name,selected,proteins,cfg,exclude=0,description=f'Boundary sensitivity: human {bounds}, worm {cfg.worm_domain}')
    return fits,seqpairs,summary


def candidate_analysis(proteins,seqpairs,tm,fits,sensitivity,forced,cfg):
    h,w=proteins; hs=cfg.human_site-1
    candidates=set(range(cfg.candidates[0],cfg.candidates[1]+1))
    for name in ('global_sequence_refined','global_TM_align','domain_sequence','domain_TM'):
        candidates.update((np.flatnonzero(fits[name]['distances']<=8)+1).tolist())
    sse=secondary_structure(w); human_sse=secondary_structure(h)
    rows=[]; longrows=[]
    hphi,hpsi=backbone_angles(h,hs)
    for number in sorted(candidates):
        j=number-1
        seqhit=seqpairs[seqpairs[:,1]==j,0];tmhit=tm['pairs'][tm['pairs'][:,1]==j,0]
        frac=float((sensitivity.worm_at_human_site==number).mean())
        phi,psi=backbone_angles(w,j)
        scoreloss=forced.loc[forced.worm_residue==number,'loss_from_unconstrained_optimum']
        row=dict(worm_residue=number,aa=w['sequence'][j],plddt=float(w['plddt'][j]),secondary_structure=str(sse[j]),
                 human_secondary_structure=str(human_sse[hs]),same_secondary_structure=bool(sse[j]==human_sse[hs]),
                 corresponding_domain=cfg.worm_domain[0]<=number<=cfg.worm_domain[1],
                 sequence_corresponds_to_human=int(seqhit[0]+1) if len(seqhit) else None,
                 structural_corresponds_to_human=int(tmhit[0]+1) if len(tmhit) else None,
                 sequence_parameter_support_fraction=frac,independent_TM_support=bool(len(tmhit) and tmhit[0]==hs),
                 default_register_consistent=bool(len(seqhit) and seqhit[0]==hs),
                 forced_sequence_score_loss=float(scoreloss.iloc[0]) if len(scoreloss) else None,
                 phi_deg=phi,psi_deg=psi,human_phi_deg=hphi,human_psi_deg=hpsi,
                 phi_difference_deg=abs((phi-hphi+180)%360-180),psi_difference_deg=abs((psi-hpsi+180)%360-180))
        domainhit=tm['domain_pairs'][tm['domain_pairs'][:,1]==j,0]
        row['independent_domain_TM_support']=bool(len(domainhit) and domainhit[0]==hs)
        # Intramolecular contact topology is independent of any superposition.
        hd=np.linalg.norm(h['ca'][seqpairs[:,0]]-h['ca'][hs],axis=1)
        wd=np.linalg.norm(w['ca'][seqpairs[:,1]]-w['ca'][j],axis=1)
        hcontacts=(hd<=8)&(seqpairs[:,0]!=hs)
        wcontacts=(wd<=8)&(seqpairs[:,1]!=j)
        union=int((hcontacts|wcontacts).sum())
        row['contact_topology_jaccard_8A']=float((hcontacts&wcontacts).sum()/union) if union else np.nan
        row['human_8A_contacts_conserved']=int((hcontacts&wcontacts).sum())
        row['human_8A_contact_count']=int(hcontacts.sum())
        row['worm_8A_neighbor_residues']=';'.join(map(str,(np.flatnonzero(np.linalg.norm(w['ca']-w['ca'][j],axis=1)<=8)+1).tolist()))
        for name,fit in fits.items():
            row[name+'_CA_A']=float(fit['distances'][j])
            geometry=dict(method=name,worm_residue=number,aa=w['sequence'][j])
            for atom in ('N','CA','C','O'):
                if atom in h['residues'][hs] and atom in w['residues'][j]:
                    geometry[atom+'_distance_A']=float(np.linalg.norm(h['residues'][hs][atom].coord-
                        (w['residues'][j][atom].coord@fit['rotation']+fit['translation'])))
            # Directed local trajectory and carbonyl orientation in a common transform.
            if 0<j<len(w['ca'])-1:
                hv=h['ca'][hs+1]-h['ca'][hs-1];wv=(w['ca'][j+1]-w['ca'][j-1])@fit['rotation']
                geometry['backbone_tangent_angle_deg']=float(np.rad2deg(np.arccos(np.clip(np.dot(hv,wv)/np.linalg.norm(hv)/np.linalg.norm(wv),-1,1))))
            hc=h['residues'][hs]['O'].coord-h['residues'][hs]['C'].coord
            wc=(w['residues'][j]['O'].coord-w['residues'][j]['C'].coord)@fit['rotation']
            geometry['carbonyl_angle_deg']=float(np.rad2deg(np.arccos(np.clip(np.dot(hc,wc)/np.linalg.norm(hc)/np.linalg.norm(wc),-1,1))))
            # CA trajectory mismatch over candidate +/-2, without candidate-specific fitting.
            if 2<=j<len(w['ca'])-2:
                geometry['five_residue_CA_trajectory_rmsd_A']=rmsd(h['ca'][hs-2:hs+3],w['ca'][j-2:j+3]@fit['rotation']+fit['translation'])
            longrows.append(geometry)
        row['evidence_class']='sequence consensus' if frac>=.75 else 'independent structural candidate' if row['independent_TM_support'] else 'partial sequence support' if frac>0 else 'spatial/control candidate'
        rows.append(row)
    candidates=pd.DataFrame(rows)
    # Transparent evidence ordering, not an arbitrary weighted distance score.
    priority={'sequence consensus':0,'independent structural candidate':1,'partial sequence support':2,'spatial/control candidate':3}
    candidates['evidence_order']=candidates.evidence_class.map(priority)
    candidates=candidates.sort_values(['evidence_order','sequence_parameter_support_fraction','worm_residue'],ascending=[True,False,True]).drop(columns='evidence_order')
    candidates.insert(0,'display_rank',np.arange(1,len(candidates)+1))
    candidates.to_csv(Path(cfg.outdir)/'alternative_candidate_ranking.csv',index=False)
    pd.DataFrame(longrows).to_csv(Path(cfg.outdir)/'candidate_backbone_geometry.csv',index=False)
    for name,fit in fits.items():
        alternative=candidates.loc[candidates.independent_TM_support & (candidates.worm_residue!=cfg.worm_site)]
        alt=int(alternative.iloc[0].worm_residue) if len(alternative) else None
        fit['record'].update(best_alternative_worm_candidate=alt,alternative_ca_distance_A=float(fit['distances'][alt-1]) if alt else None,
                             nearest_spatial_worm_residue=int(np.argmin(fit['distances'])+1))
    return candidates,pd.DataFrame(longrows),human_sse,sse


def run_equivalence(cfg=None):
    cfg=cfg or EquivalenceConfig();out=Path(cfg.outdir);out.mkdir(parents=True,exist_ok=True)
    preserve_manifest(cfg);write_json(out/'configuration.json',asdict(cfg))
    proteins=[load_protein(a) for a in cfg.accessions];h,w=proteins
    if h['sequence'][cfg.human_site-1]!=cfg.human_expected or w['sequence'][cfg.worm_site-1]!=cfg.worm_expected:
        raise ValueError('Residue identity mismatch: STOP before analysis.')
    validation=[];confidence=[]
    for p,site in zip(proteins,(cfg.human_site,cfg.worm_site)):
        validation.append(dict(accession=p['accession'],length=len(p['sequence']),site=site,aa=p['sequence'][site-1],
            plddt=float(p['plddt'][site-1]),sha256=p['sha256'],sequence_and_numbering_match_full_canonical=True,
            isoform='Canonical full-length UniProt sequence; exact PDB sequence verified',
            no_targeting_peptide_removed=True,model_ids=[dict(entryId=m.get('entryId'),version=m.get('latestVersion'),pdbUrl=m.get('pdbUrl')) for m in p['models']]))
        for number in range(site-20,site+21):
            confidence.append(dict(accession=p['accession'],residue=number,offset=number-site,aa=p['sequence'][number-1],plddt=float(p['plddt'][number-1])))
    write_json(out/'numbering_validation.json',validation)
    pd.DataFrame(confidence).to_csv(out/'local_plddt.csv',index=False)
    _,table,_,seqstats,_=sequence_map(h,w,Config(reference_index=0,residue=cfg.human_site,expected=cfg.human_expected))
    baseline=make_aligner().align(h['sequence'],w['sequence'])[0]
    sensitivity,forced=sequence_sensitivity(proteins,cfg)
    print('Sequence sensitivity:',sensitivity[['matrix','gap_open','gap_extend','worm_at_human_site']].to_string(index=False),flush=True)
    tm=tm_alignment(proteins,cfg);print('Independent TM-align:',tm['stats'],flush=True)
    cfg.structural_alternative=tm['stats']['worm_at_human_site'] if tm['stats']['worm_at_human_site']!=cfg.worm_site else None
    write_json(out/'configuration.json',asdict(cfg))
    domain_tm=independent_domain_alignment(proteins,cfg)
    tm['domain_pairs']=domain_tm['pairs']
    fits,seqpairs,global_summary=compare_methods(proteins,table,tm,cfg)
    fits['domain_TM_independent']=fit_record('domain_TM_independent',domain_tm['pairs'],proteins,cfg,exclude=0,
        independent=True,description='Correspondence derived independently from isolated annotated KH domains; human V642, worm E615 and D616 excluded from fitting')
    fits['domain_TM_independent']['record'].update(
        human_domain_coverage_percent=100*len(fits['domain_TM_independent']['pairs'])/(cfg.human_domain[1]-cfg.human_domain[0]+1),
        worm_domain_coverage_percent=100*len(fits['domain_TM_independent']['pairs'])/(cfg.worm_domain[1]-cfg.worm_domain[0]+1))
    candidates,geometry,hsse,wsse=candidate_analysis(proteins,seqpairs,tm,fits,sensitivity,forced,cfg)
    comparison=pd.DataFrame([f['record'] for f in fits.values()])
    comparison.to_csv(out/'alignment_method_comparison.csv',index=False)
    # Keep transformation provenance synchronized with the final comparison rows.
    for name,fit in fits.items():
        path=out/'transforms'/f'{name}.json'
        saved=json.loads(path.read_text());saved['fit']=fit['record'];write_json(path,saved)
    table.to_csv(out/'sequence_correspondence.csv',index=False)
    write_json(out/'domain_annotations.json',dict(
        domain='KH RNA-binding domain / type-1 KH superfamily',
        human_uniprot=dict(boundaries=cfg.human_domain,source='cached UniProt Domain feature; annotation, not directly measured boundary'),
        human_pfam=dict(boundaries=cfg.human_pfam,source='InterPro PF00013 sequence profile match'),
        human_interpro_superfamily=dict(boundaries=cfg.human_superfamily,source='IPR036612 predicted superfamily'),
        worm_interpro_superfamily=dict(boundaries=cfg.worm_domain,source='IPR036612 computational KH type-1 superfamily match; no PF00013 hit returned'),
        human_site_sse=str(hsse[cfg.human_site-1]),worm_site_sse=str(wsse[cfg.worm_site-1]),
        sse_method='Biotite P-SEA: a=helix,b=strand,c=coil; geometry based, not experimental DSSP',
        domain_fit_note='Primary fit intersects human UniProt KH and worm independently annotated KH superfamily; alternative annotated boundaries tested.'))
    return dict(cfg=cfg,proteins=proteins,sequence_columns=baseline.indices.T,sequence_stats=seqstats,
                sensitivity=sensitivity,forced=forced,tm=tm,fits=fits,candidates=candidates,
                backbone_geometry=geometry,comparison=comparison,confidence=pd.DataFrame(confidence),domain_tm=domain_tm,
                global_summary=global_summary,human_sse=hsse,worm_sse=wsse)
