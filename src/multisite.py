"""Shared ortholog analysis followed by independent, target-excluded site analyses."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import Align
from Bio.Align import substitution_matrices
from tmtools import tm_align

from src.config import Config
from src.pipeline import fit_pairs, independent_alignment, load_inputs, writable_run
from src.run_config import analysis_sites,site_substitutions
from src.sidechain_environment import arginine_atom_separations, residue_environment
from src.structure_utils import kabsch, rmsd, superpose, write_json
from src.variant_interpretation import describe_substitution
from src.methodology import provenance, SOURCES
from tqdm.auto import tqdm


def _mapping(alignment, human_index):
    matches=alignment.indices[1,alignment.indices[0]==human_index]
    return int(matches[0])+1 if len(matches)==1 and matches[0]>=0 else None


def _shared_anchor(alignment, site_positions):
    """Choose the first mappable requested site, or None when all are gaps."""
    for position in site_positions:
        model=_mapping(alignment,int(position)-1)
        if model is not None:return int(position)-1,model-1
    return None


def _independent_site(columns, site):
    matches=[row['model_residue'] for row in columns if row['human_residue']==site]
    return matches[0] if len(matches)==1 else None


def _distance(matrix, fixed, mobile):
    return float(np.linalg.norm(fixed-(np.asarray(matrix)@np.r_[mobile,1])[:3]))


def _unresolved_report(descriptor,human_site,h,model_site=None,model_aa=None,independent_model_site=None,
                       sensitivity_support=0,sensitivity_settings=0,optimal_mapping_set=None,reason='',
                       sensitivity_non_gap_support=None):
    non_gap = sensitivity_support if sensitivity_non_gap_support is None else sensitivity_non_gap_support
    correspondence = 'unresolved_gap' if model_site is None else 'sequence_mapped'
    conservation = ('not_assessed' if model_site is None else
                    ('conserved' if model_aa == h['sequence'][human_site-1] else 'nonidentical'))
    return dict(status='unresolved',human_site=human_site,human_aa=h['sequence'][human_site-1],
        model_site=model_site,model_aa=model_aa,identity_conserved=(model_aa==h['sequence'][human_site-1] if model_aa else None),
        substitutions=site_substitutions(descriptor),variant_type=descriptor.get('type','missense'),
        variant_notations=descriptor.get('variant_notations',[]),model_variant_notations=descriptor.get('model_variant_notations',[]),
        deletion_notations=descriptor.get('deletion_notations',[]),model_deletion_notations=descriptor.get('model_deletion_notations',[]),
        reported_residue=descriptor.get('reported_residue',human_site),numbering_convention=descriptor.get('numbering_convention','precursor'),
        historical_aliases=descriptor.get('historical_aliases',[]),mature_aliases=descriptor.get('mature_aliases',[]),
        optimal_mapping_set=optimal_mapping_set or [],sensitivity_support=sensitivity_support,
        sensitivity_settings=sensitivity_settings,alternative_mappings=[],independent_model_site=independent_model_site,
        sequence_and_structure_agree=(model_site==independent_model_site if model_site else None),plddt=dict(human=float(h['plddt'][human_site-1]),model=None),
        resolution_reason=reason,correspondence_status=correspondence,
        structural_support_status=('not_assessed' if model_site is None else 'insufficient_local_fit'),
        reference_conservation_status=conservation,modeling_suitability='not_eligible',
        sensitivity_exact_support=int(sensitivity_support),sensitivity_non_gap_support=int(non_gap))


def _domain_alignment(proteins, pairs, bounds, site):
    h,w=proteins;hb,wb=bounds['human'],bounds['model']
    subset=pairs[(pairs[:,0]+1>=hb[0])&(pairs[:,0]+1<=hb[1])&
                 (pairs[:,1]+1>=wb[0])&(pairs[:,1]+1<=wb[1])]
    if len(subset)<3:return {'status':'insufficient matched pairs'}
    fit=fit_pairs(proteins,subset,site,0,('CA',))
    rr=tm_align(w['ca'][wb[0]-1:wb[1]],h['ca'][hb[0]-1:hb[1]],
        w['sequence'][wb[0]-1:wb[1]],h['sequence'][hb[0]-1:hb[1]])
    hi=hb[0]-2;wi=wb[0]-2;mapping=None
    for a,b in zip(rr.seqyA,rr.seqxA):
        if a!='-':hi+=1
        if b!='-':wi+=1
        if a!='-' and hi==site[0]:mapping=wi+1 if b!='-' else None
    return dict(bounds=bounds,sequence_constrained=fit,
        independent=dict(model_at_human_site=mapping,rmsd_A=float(rr.rmsd),
            human_tm_score=float(rr.tm_norm_chain2),model_tm_score=float(rr.tm_norm_chain1)))


class LocalFitError(ValueError):
    def __init__(self, reason, diagnostics):
        super().__init__(reason)
        self.diagnostics=diagnostics


def _local_fit(proteins, pairs, site, structural, window, alternative=None):
    """Independent target-excluded local Kabsch fit with local outlier rejection."""
    h,w=proteins;pairs=np.asarray(pairs,dtype=int)
    atoms=tuple(structural['local_atoms']);guard=int(structural['local_guard'])
    min_res=int(structural.get('local_min_residues',6));min_atoms=int(structural.get('local_min_atoms',18))
    min_flank=int(structural.get('local_min_flank_residues',2));min_ret=float(structural.get('local_min_retention',.5))
    confidence=((h['plddt'][pairs[:,0]]>=structural['min_plddt']) &
                (w['plddt'][pairs[:,1]]>=structural['min_plddt']))
    confident=pairs[confidence]
    target_mask=(np.abs(confident[:,0]-site[0])>guard)&(np.abs(confident[:,1]-site[1])>guard)
    if alternative is not None:target_mask &= np.abs(confident[:,1]-(alternative-1))>guard
    candidates=confident[target_mask]
    def atom_coords(rows):
        x=[];y=[];used=[]
        for i,j in rows:
            for atom in atoms:
                if atom in h['residues'][i] and atom in w['residues'][j]:
                    x.append(h['residues'][i][atom].coord);y.append(w['residues'][j][atom].coord)
                    used.append(dict(human_residue=int(i+1),model_residue=int(j+1),atom=atom))
        return np.asarray(x,float),np.asarray(y,float),used
    def residue_count(used):
        return len({(row['human_residue'],row['model_residue']) for row in used})
    x0,y0,used0=atom_coords(candidates)
    fitting_residues0=residue_count(used0)
    left=min(int(np.sum(candidates[:,0]<site[0]-guard)),int(np.sum(candidates[:,1]<site[1]-guard))) if len(candidates) else 0
    right=min(int(np.sum(candidates[:,0]>site[0]+guard)),int(np.sum(candidates[:,1]>site[1]+guard))) if len(candidates) else 0
    diagnostics=dict(window=window,initial_candidate_residues=int(len(pairs)),initial_candidate_atoms=int(sum(
        1 for i,j in pairs for atom in atoms if atom in h['residues'][i] and atom in w['residues'][j])),
        confidence_filtered_residues=int(len(confident)),confidence_filtered_atoms=int(len(atom_coords(confident)[0])),
        target_excluded_residues=int(len(candidates)),target_excluded_atoms=int(len(x0)),
        flank_left=int(left),flank_right=int(right),min_required_residues=min_res,min_required_atoms=min_atoms,
        min_required_flank_residues=min_flank,min_required_retention=min_ret,
        outlier_rejected_residues=0,retained_residues=0,retained_atoms=0,retained_positions=[],
        initial_rmsd_A=None,final_rmsd_A=None,held_out_target_CA_distance_A=None,iterations=0,
        rejection_reason=None,history=[],retention_fraction=None)
    if fitting_residues0<min_res or len(x0)<min_atoms or left<min_flank or right<min_flank:
        raise LocalFitError('Insufficient confidence-filtered, target-excluded local coverage.',diagnostics)
    rotation=translation=None;active=np.ones(len(candidates),dtype=bool);initial_rmsd=None
    for iteration in range(int(structural['max_iterations'])):
        x,y,used=atom_coords(candidates[active])
        if len(x)<min_atoms or residue_count(used)<min_res:
            raise LocalFitError('Local outlier rejection left insufficient fitting coverage.',diagnostics)
        rotation,translation=kabsch(x,y)
        if min(np.linalg.matrix_rank(x-x.mean(0)),np.linalg.matrix_rank(y-y.mean(0)))<2:
            raise LocalFitError('Degenerate fitting geometry.',diagnostics)
        if initial_rmsd is None:initial_rmsd=rmsd(x,y@rotation+translation)
        ca_dist=np.linalg.norm(h['ca'][candidates[active,0]]-(w['ca'][candidates[active,1]]@rotation+translation),axis=1)
        keep=ca_dist<=float(structural['outlier_distance'])
        proposed=int(keep.sum());retention=proposed/len(candidates)
        active_indices=np.flatnonzero(active)
        proposed_residues=residue_count(atom_coords(candidates[active_indices[keep]])[2]) if proposed else 0
        survivors=candidates[active_indices[keep]]
        positions=lambda rows:[dict(human_residue=int(i+1),model_residue=int(j+1),
            human_offset=int(i-site[0]),model_offset=int(j-site[1])) for i,j in rows]
        diagnostics['history'].append(dict(iteration=iteration+1,rmsd_A=float(rmsd(x,y@rotation+translation)),
            proposed_survivors=positions(survivors),rejected_pairs=positions(candidates[active_indices[~keep]]),
            retention_fraction=retention,left=int(sum(survivors[:,0]<site[0]-guard)),
            right=int(sum(survivors[:,0]>site[0]+guard))))
        if keep.all():break
        if proposed_residues<min_res or retention<min_ret:
            diagnostics.update(outlier_rejected_residues=int(len(candidates)-proposed),iterations=iteration+1,
                initial_rmsd_A=float(initial_rmsd),retained_residues=proposed_residues,
                retained_atoms=len(atom_coords(survivors)[0]),retained_positions=positions(survivors),
                retention_fraction=retention)
            raise LocalFitError('Local outlier rejection exceeded coverage/retention requirements.',diagnostics)
        active[active_indices[~keep]]=False
    else:
        raise LocalFitError('Local Kabsch refitting did not converge within max_iterations.',diagnostics)
    x,y,used=atom_coords(candidates[active]);final_rmsd=rmsd(x,y@rotation+translation)
    matrix=np.eye(4);matrix[:3,:3]=rotation.T;matrix[:3,3]=translation
    retained=candidates[active];positions=[dict(human_offset=int(i-site[0]),model_offset=int(j-site[1]),
        human_residue=int(i+1),model_residue=int(j+1)) for i,j in retained]
    retained_left=min(int(np.sum(retained[:,0]<site[0]-guard)),int(np.sum(retained[:,1]<site[1]-guard)))
    retained_right=min(int(np.sum(retained[:,0]>site[0]+guard)),int(np.sum(retained[:,1]>site[1]+guard)))
    if retained_left<min_flank or retained_right<min_flank:
        diagnostics.update(outlier_rejected_residues=int(len(candidates)-len(retained)),retained_residues=int(residue_count(used)),
            retained_atoms=int(len(x)),retained_positions=positions,initial_rmsd_A=float(initial_rmsd),
            retained_flank_left=retained_left,retained_flank_right=retained_right,
            retention_fraction=float(len(retained)/len(candidates)),diagnostic_final_rmsd_A=float(final_rmsd),
            diagnostic_target_distance_A=float(np.linalg.norm(h['ca'][site[0]]-(w['ca'][site[1]]@rotation+translation))))
        raise LocalFitError('Local outlier rejection left insufficient bilateral flank coverage.',diagnostics)
    diagnostics.update(outlier_rejected_residues=int(len(candidates)-len(retained)),retained_residues=int(residue_count(used)),
        retained_atoms=int(len(x)),retained_positions=positions,initial_rmsd_A=float(initial_rmsd),
        final_rmsd_A=float(final_rmsd),held_out_target_CA_distance_A=float(np.linalg.norm(
            h['ca'][site[0]]-(w['ca'][site[1]]@rotation+translation))),iterations=iteration+1,
        retention_fraction=float(len(retained)/len(candidates)),retained_flank_left=retained_left,
        retained_flank_right=retained_right)
    diagnostics['rmsd_A']=diagnostics['final_rmsd_A']
    diagnostics['variant_ca_distance_A']=diagnostics['held_out_target_CA_distance_A']
    return dict(matrix=matrix.tolist(),fit_atoms=used,fit=diagnostics)


def run_multisite_analysis(config, root, fetch=True):
    """Run global work once; write each site's evidence under analysis/sites/.

    Supports one or more sites. A per-site `domains` mapping can set independent
    boundaries without changing the shared global alignment or transformation.
    """
    writable_run(root);sites=analysis_sites(config);root=Path(root)
    if (root/'analysis/summary.json').exists():
        raise FileExistsError('Analysis already exists. Resume through the workflow or choose a new run directory.')
    out=root/'analysis';out.mkdir(exist_ok=True)
    proteins=load_inputs(config,root,fetch=fetch);h,w=proteins
    from src.run_config import configuration_template
    s=config['sequence'];sc={**configuration_template()['structural'],**config['structural']}
    aligner=Align.PairwiseAligner(mode='global',substitution_matrix=substitution_matrices.load(s['matrix']),
        open_gap_score=s['gap_open'],extend_gap_score=s['gap_extend'])
    optimal=aligner.align(h['sequence'],w['sequence']);alignment=optimal[0]
    pd.DataFrame([dict(column=k,human_residue=int(i+1) if i>=0 else 0,
        human_aa=h['sequence'][i] if i>=0 else '-',model_residue=int(j+1) if j>=0 else 0,
        model_aa=w['sequence'][j] if j>=0 else '-')
        for k,(i,j) in enumerate(alignment.indices.T)]).to_csv(out/'alignment_columns.csv',index=False)
    pairs=alignment.indices.T;pairs=pairs[(pairs>=0).all(1)]
    site_positions=[int(x['human_residue']) for x in sites]
    for site in sites:
        n=int(site['human_residue'])
        if n>len(h['sequence']) or h['sequence'][n-1]!=site['expected_human_aa']:
            raise ValueError(f'Human site {n} is {h["sequence"][n-1] if n<=len(h["sequence"]) else "out of range"}, expected {site["expected_human_aa"]}.')
    table=pd.DataFrame([dict(human_residue=int(i+1),human_aa=h['sequence'][i],
        model_residue=int(j+1),model_aa=w['sequence'][j],identical=h['sequence'][i]==w['sequence'][j],
        human_plddt=float(h['plddt'][i]),model_plddt=float(w['plddt'][j])) for i,j in pairs])
    table.to_csv(out/'residue_correspondence.csv',index=False)
    (out/'sequence_alignment.txt').write_text(str(alignment),encoding='utf-8')
    optimum_sets={n:set() for n in site_positions};optimal_count=0
    for candidate in optimal:
        for n in site_positions:optimum_sets[n].add(_mapping(candidate,n-1))
        optimal_count+=1
        if optimal_count>=10000:break
    sensitivity=[]
    for matrix in tqdm(s['matrices'],desc='Sequence sensitivity matrices',leave=False):
        for gap_open,gap_extend in s['gap_settings']:
            a=Align.PairwiseAligner(mode='global',substitution_matrix=substitution_matrices.load(matrix),
                open_gap_score=gap_open,extend_gap_score=gap_extend)
            solutions=a.align(h['sequence'],w['sequence']);one=solutions[0]
            row=dict(matrix=matrix,gap_open=gap_open,gap_extend=gap_extend,score=float(one.score),
                mappings={},optimal_mapping_sets={},optimal_alignments_examined=0,exhaustive=False)
            sets={n:set() for n in site_positions}
            for item in solutions:
                for n in site_positions:sets[n].add(_mapping(item,n-1))
                row['optimal_alignments_examined']+=1
                if row['optimal_alignments_examined']>=1000:break
            row['exhaustive']=row['optimal_alignments_examined']<1000
            row['mappings']={str(n):_mapping(one,n-1) for n in site_positions}
            row['optimal_mapping_sets']={str(n):sorted(sets[n],key=lambda value:(value is None,value or 0)) for n in site_positions}
            sensitivity.append(row)
    write_json(out/'sequence_sensitivity.json',sensitivity)
    base=Config(min_plddt=sc['min_plddt'],max_distance=sc['outlier_distance'],iterations=sc['max_iterations'])
    first=_shared_anchor(alignment,site_positions)
    # Shared fitting uses all eligible sequence-corresponded pairs and does not
    # require any particular requested site to be mappable.
    _,_,global_matrix,global_stats=superpose(h,w,table.rename(columns={'model_residue':'worm_residue'}).copy(),first,base)
    write_json(out/'global_transform.json',dict(matrix=global_matrix.tolist(),fit=global_stats))
    independent=independent_alignment(proteins,first) if sc.get('independent_alignment',True) else None
    if independent:
        pd.DataFrame(independent['columns']).to_csv(out/'independent_correspondence.csv',index=False)
        write_json(out/'independent_alignment.json',{k:v for k,v in independent.items() if k!='pairs'})
    shared=dict(run_id=config['run_id'],accessions=[p['accession'] for p in proteins],
        lengths=[len(p['sequence']) for p in proteins],model_ids=[p['models'][0]['entryId'] for p in proteins],
        sequence_identity_percent=100*float(table.identical.mean()),aligned_pairs=len(table),
        human_coverage_percent=100*len(table)/len(h['sequence']),
        model_coverage_percent=100*len(table)/len(w['sequence']),
        optimal_alignments_examined=optimal_count,optimal_mapping_sets={str(k):sorted(v,key=lambda x:(x is None,x or 0)) for k,v in optimum_sets.items()},
        global_fit=global_stats,independent_full_protein=independent['summary'] if independent else None,
        sensitivity_settings=len(sensitivity))
    write_json(out/'shared_summary.json',shared)
    reports=[]
    for descriptor in sites:
        human_site=int(descriptor['human_residue']);model_site=_mapping(alignment,human_site-1)
        tm_hit=_independent_site(independent['columns'],human_site) if independent else None
        sensitivity_hits={row['mappings'][str(human_site)] for row in sensitivity}
        if model_site is None:
            report=_unresolved_report(descriptor,human_site,h,independent_model_site=tm_hit,
                sensitivity_support=0,
                sensitivity_settings=len(sensitivity),optimal_mapping_set=shared['optimal_mapping_sets'][str(human_site)],
                sensitivity_non_gap_support=sum(row['mappings'][str(human_site)] is not None for row in sensitivity),
                reason='Global sequence alignment maps this human target to a gap; no site-specific backbone or environment analysis was performed.')
            report['alternative_mappings']=sorted(x for x in sensitivity_hits if x is not None)
            report['local_methods']={source:[dict(source=source,window=win,valid=False,
                rejection_reason='No candidate target assignment: primary sequence mapping is a gap.',
                retained_residues=None,retained_atoms=None,retention_fraction=None,
                initial_rmsd_A=None,final_rmsd_A=None,held_out_target_CA_distance_A=None)
                for win in sc['local_windows']] for source in SOURCES}
            reports.append(report)
            continue
        if descriptor.get('model_candidate_residue') and descriptor['model_candidate_residue']!=model_site:
            raise ValueError(f'Configured candidate disagrees with sequence mapping at {human_site}.')
        if descriptor.get('expected_model_aa') and descriptor['expected_model_aa']!=w['sequence'][model_site-1]:
            raise ValueError(f'Model identity disagrees with configuration at {model_site}.')
        site=(human_site-1,model_site-1);site_out=out/'sites'/f'{h["sequence"][site[0]]}{human_site}'
        (site_out/'transforms').mkdir(parents=True,exist_ok=True)
        cols=np.flatnonzero((alignment.indices[0]>=site[0]-13)&(alignment.indices[0]<=site[0]+13))
        (site_out/'local_sequence_alignment.txt').write_text(str(alignment[:,cols[0]:cols[-1]+1]),encoding='utf-8')
        window_pairs=pairs[(pairs[:,0]>=site[0]-13)&(pairs[:,0]<=site[0]+13)]
        local_identity=sum(h['sequence'][i]==w['sequence'][j] for i,j in window_pairs)
        alternatives=[]
        if tm_hit and tm_hit!=model_site:alternatives.append(tm_hit)
        alternatives.extend(x for x in sensitivity_hits if x is not None and x!=model_site)
        fits=[];local_transforms={};method_fits={}
        tm_pairs=independent['pairs'] if independent else np.empty((0,2),int)
        common=set(map(tuple,tm_pairs))
        consensus=np.asarray([p for p in pairs if tuple(p) in common],int).reshape(-1,2)
        for source,source_pairs in zip(SOURCES,(pairs,tm_pairs,consensus)):
            method_fits[source]=[]
            for window in sc['local_windows']:
                subset=source_pairs[np.abs(source_pairs[:,0]-site[0])<=window]
                alternative=tm_hit if sc.get('exclude_independent_candidate') and tm_hit!=model_site else None
                try:fit=_local_fit(proteins,subset,site,sc,window,alternative)
                except LocalFitError as exc:
                    diagnostics=exc.diagnostics
                    diagnostics.update(valid=False,source=source,rejection_reason=str(exc),status=str(exc),
                        candidate_target=dict(human=human_site,model=model_site))
                else:
                    diagnostics=fit['fit'];diagnostics.update(valid=True,source=source,
                        candidate_target=dict(human=human_site,model=model_site),
                        independent_validation_of_tm_align=False)
                    write_json(site_out/'transforms'/f'local_{source}_{window}.json',fit)
                    if source=='sequence':
                        local_transforms[window]=fit
                        write_json(site_out/'transforms'/f'local_{window}.json',fit)
                method_fits[source].append(diagnostics)
                if source=='sequence':fits.append(diagnostics)
        selected=(local_transforms.get(10) or local_transforms[min(local_transforms,key=lambda x:abs(x-10))]) if local_transforms else None
        if selected:write_json(site_out/'transforms/local.json',selected)
        bounds=descriptor.get('domains') or sc.get('domains')
        domain=_domain_alignment(proteins,pairs,bounds,site) if bounds else None
        if domain:write_json(site_out/'domain_alignment.json',domain)
        candidate_rows=[]
        for n in range(max(1,model_site-12),min(len(w['ca']),model_site+12)+1):
            candidate_rows.append(dict(model_residue=n,aa=w['sequence'][n-1],
                global_CA_distance_A=_distance(global_matrix,h['ca'][site[0]],w['ca'][n-1]),
                local_CA_distance_A=_distance(selected['matrix'],h['ca'][site[0]],w['ca'][n-1]) if selected else None,
                sequence_settings_support=sum(row['mappings'][str(human_site)]==n for row in sensitivity),
                independent_support=tm_hit==n))
        pd.DataFrame(candidate_rows).to_csv(site_out/'candidate_comparison.csv',index=False)
        human_env=residue_environment(h,human_site);model_env=residue_environment(w,model_site)
        write_json(site_out/'human_environment.json',human_env)
        write_json(site_out/'model_environment.json',model_env)
        sidechain=(arginine_atom_separations(h['residues'][site[0]],w['residues'][site[1]],selected['matrix'])
            if selected and h['sequence'][site[0]]==w['sequence'][site[1]]=='R' else None)
        report=dict(human_site=human_site,human_aa=h['sequence'][site[0]],model_site=model_site,
            model_aa=w['sequence'][site[1]],identity_conserved=h['sequence'][site[0]]==w['sequence'][site[1]],
            substitutions=site_substitutions(descriptor),variant_type=descriptor.get('type','missense'),
            variant_notations=descriptor.get('variant_notations',[]),
            model_variant_notations=descriptor.get('model_variant_notations',[]),
            deletion_notations=descriptor.get('deletion_notations',[]),
            model_deletion_notations=descriptor.get('model_deletion_notations',[]),
            reported_residue=descriptor.get('reported_residue',human_site),
            numbering_convention=descriptor.get('numbering_convention','precursor'),
            historical_aliases=descriptor.get('historical_aliases',[]),
            mature_aliases=descriptor.get('mature_aliases',[]),
            optimal_mapping_set=shared['optimal_mapping_sets'][str(human_site)],
            sensitivity_support=sum(row['mappings'][str(human_site)]==model_site for row in sensitivity),
            sensitivity_settings=len(sensitivity),alternative_mappings=sorted(set(alternatives)),
            independent_model_site=tm_hit,sequence_and_structure_agree=tm_hit==model_site,
            correspondence_status=('sequence_and_independent_structure_agree' if tm_hit==model_site
                                   else 'sequence_mapped_independent_structure_disagrees'),
            structural_support_status=('sequence_local_fit_valid' if selected else 'sequence_local_fit_invalid'),
            reference_conservation_status=('conserved' if h['sequence'][site[0]]==w['sequence'][site[1]] else 'nonidentical'),
            modeling_suitability='requires_biological_review_not_established',
            status='candidate',local_methods=method_fits,
            review_flags=(['Primary optimal alignment is ambiguous or enumeration incomplete.'] if optimum_sets[human_site]!={model_site} or optimal_count>=10000 else [])+
                (['Sequence sensitivity is not unanimous.'] if sum(row['mappings'][str(human_site)]==model_site for row in sensitivity)!=len(sensitivity) else [])+
                (['Independent structural correspondence disagrees.'] if tm_hit!=model_site else []),
            sensitivity_exact_support=sum(row['mappings'][str(human_site)]==model_site for row in sensitivity),
            sensitivity_non_gap_support=sum(row['mappings'][str(human_site)] is not None for row in sensitivity),
            local_27_residue_window=dict(human_range=[max(1,human_site-13),min(len(h['sequence']),human_site+13)],
                aligned_pairs=len(window_pairs),identical_pairs=local_identity,
                identity_percent=100*local_identity/len(window_pairs) if len(window_pairs) else None),
            global_CA_distance_A=_distance(global_matrix,h['ca'][site[0]],w['ca'][site[1]]),
            local_windows=fits,selected_local_fit=selected['fit'] if selected else None,
            domain=domain,plddt=dict(human=float(h['plddt'][site[0]]),model=float(w['plddt'][site[1]])),
            terminal_plddt=dict(human_last_20_mean=float(h['plddt'][-20:].mean()),
                human_last_20_min=float(h['plddt'][-20:].min()),model_last_20_mean=float(w['plddt'][-20:].mean()),
                model_last_20_min=float(w['plddt'][-20:].min())),
            relative_sasa=dict(human=human_env['relative_sasa'],model=model_env['relative_sasa']),
            sidechain_atom_separations=sidechain)
        write_json(site_out/'summary.json',report);reports.append(report)
    for report in reports:
        report['evidence']=dict(candidate_position=report['model_site'],
            sequence=dict(exact_count=report['sensitivity_exact_support'],non_gap_count=report['sensitivity_non_gap_support'],
                          denominator=report['sensitivity_settings'],optimal_mapping_set=report['optimal_mapping_set']),
            independent_structure=dict(model_site=report['independent_model_site'],agrees=report['sequence_and_structure_agree']),
            global_structure=dict(target_CA_distance_A=report.get('global_CA_distance_A')),
            domain_structure=report.get('domain'),local_structure=report.get('local_methods',{}),
            reference_conserved=report['identity_conserved'],modeling_suitability=report['modeling_suitability'])
        if report['model_site'] is not None:
            write_json(out/'sites'/f'{report["human_aa"]}{report["human_site"]}'/'summary.json',report)
    method=provenance(root,sc);write_json(out/'methodology.json',method)
    summary=dict(methodology=method,shared=shared,sites=reports,limitations=[
        'AlphaFold models are predicted wild-type monomers; pLDDT does not validate interface geometry.',
        'Hydrogen bonds and salt bridges are heavy-atom hypotheses without hydrogens or protonation modeling.',
        'Sequence and structural correspondence do not establish equivalent functional or disease effects.',
        'Listed variants are interpreted independently; no combined mutant or haplotype is inferred.'])
    write_json(out/'summary.json',summary)
    pd.DataFrame([dict(human_site=r['human_site'],human_aa=r['human_aa'],model_site=r['model_site'],
        status=r.get('status','resolved'),
        model_aa=r['model_aa'],identity_conserved=r['identity_conserved'],
        sensitivity_support=r['sensitivity_support'],sensitivity_settings=r['sensitivity_settings'],
        sensitivity_exact_count=r['sensitivity_exact_support'],sensitivity_non_gap_count=r['sensitivity_non_gap_support'],
        modeling_suitability=r['modeling_suitability'],review_flags='; '.join(r.get('review_flags',[])),
        independent_model_site=r['independent_model_site'],global_CA_distance_A=r.get('global_CA_distance_A'),
        local_CA_distance_A=(r['selected_local_fit']['variant_ca_distance_A'] if r.get('selected_local_fit') else None),
        local_backbone_RMSD_A=(r['selected_local_fit']['rmsd_A'] if r.get('selected_local_fit') else None),
        human_plddt=r['plddt']['human'],model_plddt=r['plddt'].get('model'),
        human_relative_sasa=r.get('relative_sasa',{}).get('human'),model_relative_sasa=r.get('relative_sasa',{}).get('model'))
        for r in reports]).to_csv(out/'site_comparison.csv',index=False)
    interpretation_rows=[]
    for r in reports:
        for sub in r['substitutions']:
            interpretation_rows.append(dict(human_site=r['human_site'],model_site=r['model_site'],
                human_variant=sub.get('human_variant') or f"{r['human_aa']}{r['human_site']}{sub['human_alt']}",
                model_variant=sub.get('model_variant') or (f"{r['model_aa']}{r['model_site']}{sub['model_alt']}" if sub.get('model_alt') else ''),
                variant_type='missense',**describe_substitution(r['human_aa'],sub['human_alt'])))
        if r['variant_type']=='deletion' or r['deletion_notations']:
            interpretation_rows.append(dict(human_site=r['human_site'],model_site=r['model_site'],
                human_variant=r['deletion_notations'][0] if r['deletion_notations'] else f"{r['human_aa']}{r['human_site']}del",
                model_variant=r['model_deletion_notations'][0] if r['model_deletion_notations'] else '',
                variant_type='deletion',interpretation='Single-residue deletion; local structural consequence is unmodeled.'))
    pd.DataFrame(interpretation_rows).to_csv(out/'substitution_interpretation.csv',index=False)
    from src.scientific_reporting import summary_markdown
    (out/'summary.md').write_text(summary_markdown(summary,pd.DataFrame(interpretation_rows)),encoding='utf-8')
    return summary
