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
from src.structure_utils import superpose, write_json
from src.variant_interpretation import describe_substitution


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
                       sensitivity_support=0,sensitivity_settings=0,optimal_mapping_set=None,reason=''):
    return dict(status='unresolved',human_site=human_site,human_aa=h['sequence'][human_site-1],
        model_site=model_site,model_aa=model_aa,identity_conserved=False,
        substitutions=site_substitutions(descriptor),variant_type=descriptor.get('type','missense'),
        variant_notations=descriptor.get('variant_notations',[]),model_variant_notations=descriptor.get('model_variant_notations',[]),
        deletion_notations=descriptor.get('deletion_notations',[]),model_deletion_notations=descriptor.get('model_deletion_notations',[]),
        reported_residue=descriptor.get('reported_residue',human_site),numbering_convention=descriptor.get('numbering_convention','precursor'),
        historical_aliases=descriptor.get('historical_aliases',[]),mature_aliases=descriptor.get('mature_aliases',[]),
        optimal_mapping_set=optimal_mapping_set or [],sensitivity_support=sensitivity_support,
        sensitivity_settings=sensitivity_settings,alternative_mappings=[],independent_model_site=independent_model_site,
        sequence_and_structure_agree=False,plddt=dict(human=float(h['plddt'][human_site-1]),model=None),
        resolution_reason=reason)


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


def run_multisite_analysis(config, root, fetch=True):
    """Run global work once; write each site's evidence under analysis/sites/.

    Supports one or more sites. A per-site `domains` mapping can set independent
    boundaries without changing the shared global alignment or transformation.
    """
    writable_run(root);sites=analysis_sites(config);root=Path(root)
    out=root/'analysis';out.mkdir(exist_ok=True)
    proteins=load_inputs(config,root,fetch=fetch);h,w=proteins
    s=config['sequence'];sc=config['structural']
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
    for matrix in s['matrices']:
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
                sensitivity_support=sum(row['mappings'][str(human_site)] is not None for row in sensitivity),
                sensitivity_settings=len(sensitivity),optimal_mapping_set=shared['optimal_mapping_sets'][str(human_site)],
                reason='Global sequence alignment maps this human target to a gap; no site-specific backbone or environment analysis was performed.')
            report['alternative_mappings']=sorted(x for x in sensitivity_hits if x is not None)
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
        fits=[];local_transforms={}
        for window in sc['local_windows']:
            subset=pairs[np.abs(pairs[:,0]-site[0])<=window]
            alternative=tm_hit if sc.get('exclude_independent_candidate') and tm_hit!=model_site else None
            try:raw_fit=fit_pairs(proteins,subset,site,sc['local_guard'],tuple(sc['local_atoms']),alternative)
            except ValueError as exc:
                fits.append(dict(window=window,status=str(exc),human_range=[int(subset[:,0].min()+1),int(subset[:,0].max()+1)] if len(subset) else None))
                continue
            # Reject sequence-register outliers using the shared global fit,
            # before a separate target-excluded local backbone fit. This keeps
            # the selection criterion independent of the held-out target.
            global_distances=np.array([_distance(global_matrix,h['ca'][i],w['ca'][j]) for i,j in subset])
            keep=((global_distances<=sc['outlier_distance']) &
                (h['plddt'][subset[:,0]]>=sc['min_plddt']) & (w['plddt'][subset[:,1]]>=sc['min_plddt']))
            consistent=subset[keep]
            excluded=[dict(human_residue=int(i+1),model_residue=int(j+1),
                global_CA_distance_A=float(d)) for (i,j),d,ok in zip(subset,global_distances,keep) if not ok]
            try:fit=fit_pairs(proteins,consistent,site,sc['local_guard'],tuple(sc['local_atoms']),alternative)
            except ValueError as exc:
                fits.append(dict(window=window,status='insufficient globally consistent flanks: '+str(exc),
                    raw_unfiltered_fit=raw_fit['fit'],excluded_pairs=excluded))
                continue
            fit['fit'].update(window=window,human_range=[int(subset[:,0].min()+1),int(subset[:,0].max()+1)],
                model_range=[int(subset[:,1].min()+1),int(subset[:,1].max()+1)],
                asymmetric_or_truncated=bool(subset[:,0].min()>site[0]-window or subset[:,0].max()<site[0]+window),
                selection='Flanking pairs within configured global C-alpha threshold and pLDDT floor; target excluded from local fit',
                global_CA_threshold_A=sc['outlier_distance'],raw_unfiltered_fit=raw_fit['fit'],
                excluded_pairs=excluded)
            write_json(site_out/'transforms'/f'local_{window}.json',fit)
            local_transforms[window]=fit;fits.append(fit['fit'])
        if not local_transforms:
            reports.append(_unresolved_report(descriptor,human_site,h,model_site=model_site,model_aa=w['sequence'][model_site-1],
                independent_model_site=tm_hit,sensitivity_support=sum(row['mappings'][str(human_site)]==model_site for row in sensitivity),
                sensitivity_settings=len(sensitivity),optimal_mapping_set=shared['optimal_mapping_sets'][str(human_site)],
                reason=f'No viable target-excluded local backbone fit at the mapped model residue {model_site}; site remains unresolved.'))
            continue
        selected=local_transforms.get(10) or local_transforms[min(local_transforms,key=lambda x:abs(x-10))]
        write_json(site_out/'transforms/local.json',selected)
        bounds=descriptor.get('domains') or sc.get('domains')
        domain=_domain_alignment(proteins,pairs,bounds,site) if bounds else None
        if domain:write_json(site_out/'domain_alignment.json',domain)
        candidate_rows=[]
        for n in range(max(1,model_site-12),min(len(w['ca']),model_site+12)+1):
            candidate_rows.append(dict(model_residue=n,aa=w['sequence'][n-1],
                global_CA_distance_A=_distance(global_matrix,h['ca'][site[0]],w['ca'][n-1]),
                local_CA_distance_A=_distance(selected['matrix'],h['ca'][site[0]],w['ca'][n-1]),
                sequence_settings_support=sum(row['mappings'][str(human_site)]==n for row in sensitivity),
                independent_support=tm_hit==n))
        pd.DataFrame(candidate_rows).to_csv(site_out/'candidate_comparison.csv',index=False)
        human_env=residue_environment(h,human_site);model_env=residue_environment(w,model_site)
        write_json(site_out/'human_environment.json',human_env)
        write_json(site_out/'model_environment.json',model_env)
        sidechain=(arginine_atom_separations(h['residues'][site[0]],w['residues'][site[1]],selected['matrix'])
            if h['sequence'][site[0]]==w['sequence'][site[1]]=='R' else None)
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
            local_27_residue_window=dict(human_range=[max(1,human_site-13),min(len(h['sequence']),human_site+13)],
                aligned_pairs=len(window_pairs),identical_pairs=local_identity,
                identity_percent=100*local_identity/len(window_pairs) if len(window_pairs) else None),
            global_CA_distance_A=_distance(global_matrix,h['ca'][site[0]],w['ca'][site[1]]),
            local_windows=fits,selected_local_fit=selected['fit'],
            domain=domain,plddt=dict(human=float(h['plddt'][site[0]]),model=float(w['plddt'][site[1]])),
            terminal_plddt=dict(human_last_20_mean=float(h['plddt'][-20:].mean()),
                human_last_20_min=float(h['plddt'][-20:].min()),model_last_20_mean=float(w['plddt'][-20:].mean()),
                model_last_20_min=float(w['plddt'][-20:].min())),
            relative_sasa=dict(human=human_env['relative_sasa'],model=model_env['relative_sasa']),
            sidechain_atom_separations=sidechain)
        write_json(site_out/'summary.json',report);reports.append(report)
    summary=dict(shared=shared,sites=reports,limitations=[
        'AlphaFold models are predicted wild-type monomers; pLDDT does not validate interface geometry.',
        'Hydrogen bonds and salt bridges are heavy-atom hypotheses without hydrogens or protonation modeling.',
        'Sequence and structural correspondence do not establish equivalent functional or disease effects.',
        'Listed variants are interpreted independently; no combined mutant or haplotype is inferred.'])
    write_json(out/'summary.json',summary)
    pd.DataFrame([dict(human_site=r['human_site'],human_aa=r['human_aa'],model_site=r['model_site'],
        status=r.get('status','resolved'),
        model_aa=r['model_aa'],identity_conserved=r['identity_conserved'],
        sensitivity_support=r['sensitivity_support'],sensitivity_settings=r['sensitivity_settings'],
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
    lines=['# Structural correspondence summary','',
        f"Shared identity: {shared['sequence_identity_percent']:.2f}% across {shared['aligned_pairs']} aligned pairs.",'']
    for report in reports:
        if report.get('status')=='unresolved':
            lines.extend([f"## Human {report['human_aa']}{report['human_site']} → unresolved",'',
                f"Variants: {', '.join(report['variant_notations']) or 'not specified'}; {report['resolution_reason']}",
                f"Sequence sensitivity: {report['sensitivity_support']}/{report['sensitivity_settings']} settings yielded a model residue; independent full-protein mapping: {report['independent_model_site']}.",''])
            continue
        local=report['selected_local_fit']
        lines.extend([f"## Human {report['human_aa']}{report['human_site']} → model {report['model_aa']}{report['model_site']}",'',
            f"Variants: {', '.join(report['variant_notations']) or 'not specified'}; numbering: {report['numbering_convention']}.",
            f"Historical aliases: {', '.join(report['historical_aliases']) or 'none'}; mature aliases: {', '.join(report['mature_aliases']) or 'none'}.",
            f"Sequence sensitivity: {report['sensitivity_support']}/{report['sensitivity_settings']} settings; independent full-protein mapping: {report['independent_model_site']}.",
            f"Target-excluded local backbone RMSD: {local['rmsd_A']:.2f} Å; held-out Cα distance: {local['variant_ca_distance_A']:.2f} Å.",''])
    lines.extend(['## Limitations','']+[f'- {item}' for item in summary['limitations']])
    (out/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return summary
