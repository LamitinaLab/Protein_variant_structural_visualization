"""Reusable ortholog comparison, cached review, figures and controlled movies.

The original validated Kabsch, filtering, P-SEA cartoons and VTK actor renderer
are reused. Protein-specific assumptions are supplied only through configuration.
"""
from pathlib import Path
from types import SimpleNamespace
import json,copy
import numpy as np
import pandas as pd
from Bio import Align
from Bio.Align import substitution_matrices
from tmtools import tm_align
from src.run_config import validate_for_analysis,save_configuration
from src.structure_utils import load_protein,kabsch,rmsd,superpose,write_json
from src.config import Config
from scripts.download import download


def writable_run(root):
    root=Path(root)
    if (root/'manifest.json').exists() and not (root/'working_copy.json').exists():
        raise PermissionError('Completed archives are immutable. Restore to a new working directory first.')


def safe_file(root,relative):
    root=Path(root).resolve();p=(root/relative).resolve()
    if not p.is_relative_to(root):raise ValueError(f'Path escapes run: {relative}')
    return p


def load_inputs(config,root,fetch=False):
    root=Path(root);cache=root/'structures'
    if fetch:download([config[k]['accession'] for k in ('human','model')],cache)
    proteins=[]
    for side in ('human','model'):
        identity=config[side]
        local=safe_file(root,identity['local_structure']) if identity.get('local_structure') else None
        p=load_protein(identity['accession'],local,cache)
        meta=p['metadata'];genes=[]
        for g in meta.get('genes',[]):
            genes.extend(x.get('value') for x in [g.get('geneName',{})]+g.get('orfNames',[])+g.get('synonyms',[]))
        if meta['organism']['scientificName']!=identity['species'] or identity['gene'] not in genes:
            raise ValueError(f'{side}: gene/species mismatch with UniProt metadata.')
        proteins.append(p)
    return proteins


def align_sequences(proteins,config):
    h,w=proteins;v=config['variant'];s=config['sequence']
    aligner=Align.PairwiseAligner(mode='global',substitution_matrix=substitution_matrices.load(s['matrix']),
          open_gap_score=s['gap_open'],extend_gap_score=s['gap_extend'])
    alignments=aligner.align(h['sequence'],w['sequence']);alignment=alignments[0];hi=int(v['human_residue'])-1
    if hi>=len(h['ca']) or h['sequence'][hi]!=v['expected_human_aa']:raise ValueError('Human site identity/number mismatch.')
    mappings=set();count=0
    for al in alignments:
        mappings.add(int(al.indices[1, list(al.indices[0]).index(hi)]));count+=1
        if count>=10000:raise ValueError('Too many equal-score alignments; review correspondence.')
    if len(mappings)!=1 or min(mappings)<0:raise ValueError('Ambiguous or gapped target correspondence; review required.')
    wi=mappings.pop()
    if v.get('model_candidate_residue') is not None and wi+1!=v['model_candidate_residue']:
        raise ValueError(f'Configured model candidate disagrees with sequence mapping: {wi+1}.')
    if v.get('expected_model_aa') and w['sequence'][wi]!=v['expected_model_aa']:raise ValueError('Model candidate amino-acid mismatch.')
    pairs=alignment.indices.T;pairs=pairs[(pairs>=0).all(1)]
    rows=[dict(human_residue=int(i+1),human_aa=h['sequence'][i],worm_residue=int(j+1),worm_aa=w['sequence'][j],
               identical=h['sequence'][i]==w['sequence'][j],human_plddt=h['plddt'][i],worm_plddt=w['plddt'][j]) for i,j in pairs]
    table=pd.DataFrame(rows)
    return alignment,table,(hi,wi),dict(identity_percent=100*float(table.identical.mean()),aligned_pairs=len(table),
        human_coverage_percent=100*len(table)/len(h['sequence']),model_coverage_percent=100*len(table)/len(w['sequence']),
        definitions='Identity: identical nongap pairs / nongap pairs. Coverage: nongap pairs / each full sequence length.',optimal_solutions=count)


def independent_alignment(proteins,site):
    h,w=proteins;r=tm_align(w['ca'],h['ca'],w['sequence'],h['sequence']);i=j=-1;columns=[];pairs=[]
    for aa,bb in zip(r.seqyA,r.seqxA):
        if aa!='-':i+=1
        if bb!='-':j+=1
        columns.append(dict(human_residue=i+1 if aa!='-' else None,model_residue=j+1 if bb!='-' else None,human_aa=aa,model_aa=bb))
        if aa!='-' and bb!='-':pairs.append((i,j))
    pair=np.array(pairs)
    hit=(next(row['model_residue'] for row in columns if row['human_residue']==site[0]+1)
         if site is not None else None)
    return dict(matrix=matrix4(r.u.T,r.t).tolist(),pairs=pair,columns=columns,
        summary=dict(method='Independent full-length TM-align; no supplied sequence correspondence',human_tm_score=float(r.tm_norm_chain2),
            model_tm_score=float(r.tm_norm_chain1),reported_rmsd_A=float(r.rmsd),
            returned_transform_rmsd_A=rmsd(h['ca'][pair[:,0]],w['ca'][pair[:,1]]@r.u.T+r.t),
            matched_pairs=len(pair),model_at_human_site=hit,
            supports_sequence_site=(hit==site[1]+1 if site is not None else None)))


def matrix4(r,t):
    m=np.eye(4);m[:3,:3]=r.T;m[:3,3]=t;return m


def fit_pairs(proteins,pairs,site,guard=2,atoms=('N','CA','C'),alternative=None):
    h,w=proteins;pairs=np.asarray(pairs,dtype=int)
    mask=(np.abs(pairs[:,0]-site[0])>guard)&(np.abs(pairs[:,1]-site[1])>guard)
    if alternative is not None:mask&=np.abs(pairs[:,1]-(alternative-1))>guard
    selected=pairs[mask];x=[];y=[];used=[]
    for i,j in selected:
        for a in atoms:
            if a in h['residues'][i] and a in w['residues'][j]:
                x.append(h['residues'][i][a].coord);y.append(w['residues'][j][a].coord)
                used.append(dict(human_residue=int(i+1),worm_residue=int(j+1),atom=a))
    if len(x)<3:raise ValueError('Fewer than three fitting atoms after target exclusion.')
    x=np.array(x,dtype=float);y=np.array(y,dtype=float);r,t=kabsch(x,y)
    if not np.isclose(np.linalg.det(r),1) or not np.allclose(r@r.T,np.eye(3),atol=1e-10):raise AssertionError('Invalid rigid transform.')
    error=float(np.max(np.abs(np.linalg.norm(np.diff(y,axis=0),axis=1)-np.linalg.norm(np.diff(y@r+t,axis=0),axis=1))))
    if error>1e-8:raise AssertionError('Geometry changed.')
    return dict(matrix=matrix4(r,t).tolist(),fit_atoms=used,fit=dict(fitted_residues=len(selected),fitted_atoms=len(x),
        rmsd_A=rmsd(x,y@r+t),variant_ca_distance_A=float(np.linalg.norm(h['ca'][site[0]]-(w['ca'][site[1]]@r+t))),
        guard=guard,outliers_removed=0,distance_preservation_error_A=error))


def local_window_record(window,fit):
    """One window column, including when the saved fit already records it."""
    return {**fit['fit'],'window':window}


def run_analysis(config,root,fetch=True):
    # All newly executed configurations use the same versioned engine.
    from src.multisite import run_multisite_analysis
    return run_multisite_analysis(config,root,fetch=fetch)


def _historical_run_analysis(config,root,fetch=True):
    writable_run(root);validate_for_analysis(config);root=Path(root);out=root/'analysis';(out/'transforms').mkdir(parents=True,exist_ok=True)
    proteins=load_inputs(config,root,fetch=fetch);h,w=proteins
    al,table,site,seq=align_sequences(proteins,config)
    pairs=table[['human_residue','worm_residue']].to_numpy(dtype=int)-1
    table.to_csv(out/'residue_correspondence.csv',index=False);(out/'sequence_alignment.txt').write_text(str(al))
    cols=np.flatnonzero((al.indices[0]>=site[0]-15)&(al.indices[0]<=site[0]+15))
    (out/'local_sequence_alignment.txt').write_text(str(al[:,min(cols):max(cols)+1]))
    sensitivity=[]
    for matrix in config['sequence']['matrices']:
        for go,ge in config['sequence']['gap_settings']:
            a=Align.PairwiseAligner(mode='global',substitution_matrix=substitution_matrices.load(matrix),open_gap_score=go,extend_gap_score=ge)
            aa=a.align(h['sequence'],w['sequence'])[0];j=int(aa.indices[1,list(aa.indices[0]).index(site[0])])
            p=aa.indices.T;p=p[(p>=0).all(1)]
            sensitivity.append(dict(matrix=matrix,gap_open=go,gap_extend=ge,score=float(aa.score),model_at_human_site=j+1 if j>=0 else None,
                identity_percent=100*sum(h['sequence'][i]==w['sequence'][k] for i,k in p)/len(p),
                human_coverage_percent=100*len(p)/len(h['sequence']),model_coverage_percent=100*len(p)/len(w['sequence'])))
    pd.DataFrame(sensitivity).to_csv(out/'sequence_sensitivity.csv',index=False)
    sc=config['structural'];base=Config(min_plddt=sc['min_plddt'],max_distance=sc['outlier_distance'],iterations=sc['max_iterations'])
    r,t,m,global_stats=superpose(h,w,table,site,base)
    global_fit=dict(matrix=m.tolist(),fit=dict(rmsd_A=global_stats['refined_rmsd'],fitted_residues=global_stats['refined_pairs'],
        fitted_atoms=global_stats['refined_pairs'],variant_ca_distance_A=global_stats['variant_ca_distance']),statistics=global_stats)
    write_json(out/'transforms/global.json',global_fit)
    tm=None;alternative=None
    if sc['independent_alignment']:
        tm=independent_alignment(proteins,site);alternative=tm['summary']['model_at_human_site']
        pd.DataFrame(tm['columns']).to_csv(out/'independent_correspondence.csv',index=False)
        write_json(out/'independent_alignment.json',{k:v for k,v in tm.items() if k!='pairs'})
    if not sc.get('exclude_independent_candidate'):alternative=None
    if alternative==site[1]+1:alternative=None
    local_rows=[];fits={'global':global_fit}
    for window in sc['local_windows']:
        fit=fit_pairs(proteins,pairs[np.abs(pairs[:,0]-site[0])<=window],site,sc['local_guard'],tuple(sc['local_atoms']),alternative)
        fit['fit']['window']=window;write_json(out/f'transforms/local_{window}.json',fit)
        local_rows.append(local_window_record(window,fit))
        if window==10 or 'local' not in fits:fits['local']=fit
    if 'local' in fits:write_json(out/'transforms/local.json',fits['local'])
    pd.DataFrame(local_rows).to_csv(out/'local_windows.csv',index=False)
    domains=sc.get('domains')
    domain_tm=None
    if domains:
        hb,wb=domains['human'],domains['model']
        subset=pairs[(pairs[:,0]+1>=hb[0])&(pairs[:,0]+1<=hb[1])&(pairs[:,1]+1>=wb[0])&(pairs[:,1]+1<=wb[1])]
        domain=fit_pairs(proteins,subset,site,0,('CA',),alternative);fits['domain']=domain;write_json(out/'transforms/domain.json',domain)
        rr=tm_align(w['ca'][wb[0]-1:wb[1]],h['ca'][hb[0]-1:hb[1]],w['sequence'][wb[0]-1:wb[1]],h['sequence'][hb[0]-1:hb[1]])
        hi=hb[0]-2;wi=wb[0]-2;mapping=None
        for a,b in zip(rr.seqyA,rr.seqxA):
            if a!='-':hi+=1
            if b!='-':wi+=1
            if a!='-' and hi==site[0]:mapping=wi+1 if b!='-' else None
        domain_tm=dict(method='Independent cropped-domain TM-align; no supplied correspondence',human_tm_score=float(rr.tm_norm_chain2),
            model_tm_score=float(rr.tm_norm_chain1),reported_rmsd_A=float(rr.rmsd),model_at_human_site=mapping,boundaries=domains)
        write_json(out/'independent_domain_alignment.json',domain_tm)
    candidates=[];lo=max(1,site[1]+1-20);hi=min(len(w['ca']),site[1]+1+20)
    for n in range(lo,hi+1):
        row=dict(model_residue=n,aa=w['sequence'][n-1],plddt=float(w['plddt'][n-1]),
            sequence_support_fraction=sum(s['model_at_human_site']==n for s in sensitivity)/len(sensitivity),
            independent_support=bool(tm and tm['summary']['model_at_human_site']==n))
        for name,fit in fits.items():
            a=np.array(fit['matrix']);row[name+'_CA_distance_A']=float(np.linalg.norm(h['ca'][site[0]]-(a@np.r_[w['ca'][n-1],1])[:3]))
        candidates.append(row)
    pd.DataFrame(candidates).to_csv(out/'candidate_comparison.csv',index=False)
    summary=dict(run_id=config['run_id'],human=config['human'],model=config['model'],variant=config['variant'],
        mapped_model_residue=site[1]+1,mapped_model_aa=w['sequence'][site[1]],sequence=seq,sequence_support_settings=sum(s['model_at_human_site']==site[1]+1 for s in sensitivity),
        tested_settings=len(sensitivity),independent=tm['summary'] if tm else None,independent_domain=domain_tm,
        structural={name:fit['fit'] for name,fit in fits.items()},plddt=dict(human=float(h['plddt'][site[0]]),model=float(w['plddt'][site[1]])),
        model_identifiers=[p['models'][0].get('entryId') for p in proteins],
        interpretation='Sequence correspondence is a hypothesis supported to the extent shown by the independent and held-out local results; inspect disagreements before rendering.',
        limitations=['Predicted wild-type monomers; variant effects and functional equivalence not established.', 'Low local fit distances are not experimental coordinate accuracy.'])
    save_summary(root,summary)
    return summary


def save_summary(root,summary):
    out=Path(root)/'analysis';out.mkdir(parents=True,exist_ok=True);write_json(out/'summary.json',summary)
    text='# Structural correspondence summary\n\n'+summary['interpretation']+'\n\n'
    text+='```json\n'+json.dumps(summary,indent=2)+'\n```\n'
    (out/'summary.md').write_text(text,encoding='utf-8')


def load_summary(root):return json.loads((Path(root)/'analysis/summary.json').read_text())


def scene_data(config,root):
    proteins=load_inputs(config,root);summary=load_summary(root)
    fits={}
    if 'sites' in summary:
        selected=config.get('presentation_site')
        if selected is None and len(summary['sites'])==1:selected=summary['sites'][0]['human_site']
        matches=[s for s in summary['sites'] if s['human_site']==selected]
        if len(matches)!=1:raise ValueError('Choose presentation_site from the analyzed human sites before rendering.')
        selected=matches[0];hi=selected['human_site']-1;wi=selected['model_site']-1
        site_root=Path(root)/'analysis/sites'/f'{selected["human_aa"]}{selected["human_site"]}'
        global_source=json.loads((Path(root)/'analysis/global_transform.json').read_text())
        global_stats=global_source['fit']
        fits['global']=dict(matrix=np.array(global_source['matrix']),
            fit=dict(rmsd_A=global_stats['refined_rmsd'],fitted_residues=global_stats['refined_pairs'],
                fitted_atoms=global_stats['refined_pairs'],variant_ca_distance_A=selected['global_CA_distance_A']))
        alignment=config.get('presentation_alignment')
        if alignment and alignment!='global':
            from src.evidence import load_transform
            local_source=load_transform(root,selected,alignment)
            local_source['matrix']=np.array(local_source['matrix']);fits[alignment]=local_source
        elif alignment is None and (site_root/'transforms/local.json').is_file():
            local_source=json.loads((site_root/'transforms/local.json').read_text())
            local_source['matrix']=np.array(local_source['matrix']);fits['local']=local_source
        if selected.get('domain') and selected['domain'].get('sequence_constrained'):
            domain=selected['domain']['sequence_constrained'];domain['matrix']=np.array(domain['matrix'])
            fits['domain']=domain
    else:
        hi=config['variant']['human_residue']-1;wi=summary['mapped_model_residue']-1
        for name in ('global','local','domain'):
            p=Path(root)/'analysis/transforms'/f'{name}.json'
            if p.exists():
                fits[name]=json.loads(p.read_text());fits[name]['matrix']=np.array(fits[name]['matrix'])
    names=tuple(config[k]['name'] for k in ('human','model'))
    prefixes=tuple(config[k].get('label_prefix',config[k]['name']) for k in ('human','model'))
    labels=tuple(f'{prefix} {p["sequence"][i]}{i+1}' for prefix,p,i in zip(prefixes,proteins,(hi,wi)))
    return dict(proteins=proteins,site=(hi,wi),fits=fits,names=names,residue_labels=labels,
        heading=f'{config["human"]["gene"]} structural comparison',overview_reference_scale=summary.get('overview_reference_scale',75.),
        cartoon_config=Config(helix_width=config['rendering'].get('helix_width',1.8),strand_width=config['rendering'].get('strand_width',1.5)))


def animation_config(config,simplified=True,preview=False):
    from src.simple_presentation import SimpleConfig
    from src.refined_animation import PresentationConfig
    a=config['animation'];r=config['rendering']
    kw=dict(phases=tuple(a['simplified_phases'] if simplified else a['detailed_phases']),resolution=tuple(a['resolution']),fps=a['fps'],
        rotation_speed=a['rotation_speed'],protein_colors=tuple(r['protein_colors']),highlight_colors=tuple(r['highlight_colors']),background=r['background'],
        atom_radius=r['atom_radius'],ca_radius=r['ca_radius'],stick_radius=r['stick_radius'])
    if simplified:kw['initial_size_gain']=a.get('initial_size_gain',1.2)
    return SimpleConfig(**kw) if simplified else PresentationConfig(**kw)


def register_outputs(config,root,paths,key):
    """Keep new-run review/archive configuration synchronized with final exports."""
    root=Path(root).resolve()
    resolved=[Path(p).resolve() for p in paths]
    relative=[p.relative_to(root).as_posix() for p in resolved]
    if key=='approved_movies':
        absent_movies=[str(p) for p in resolved if not p.is_file()]
        if absent_movies:raise FileNotFoundError('Final movie missing: '+', '.join(absent_movies))
        sidecars=[p.with_suffix('.validation.json') for p in resolved]
        missing=[str(p) for p in sidecars if not p.is_file()]
        if missing:raise FileNotFoundError('Final movie validation metadata missing: '+', '.join(missing))
        sidecar_paths=[p.relative_to(root).as_posix() for p in sidecars]
        registry_path=root/'archive_payload.json'
        registry=json.loads(registry_path.read_text(encoding='utf-8')) if registry_path.exists() else []
        registry=[row for row in registry if row.get('path') not in set(relative+sidecar_paths)]
        registry.extend(dict(path=path,role='approved_movie',reason='Validated final presentation movie')
            for path in relative)
        registry.extend(dict(path=path,role='scientific_analysis',
            reason='Final movie stream and decode validation metadata') for path in sidecar_paths)
        config['required_files']=list(dict.fromkeys(config.get('required_files',[])+sidecar_paths))
    config[key]=list(dict.fromkeys(config.get(key,[])+relative))
    save_configuration(root/'config.json',config)
    if key=='approved_movies':registry_path.write_text(json.dumps(registry,indent=2),encoding='utf-8')


def fixed_simplified_scene_data(data,selected):
    """Use one saved alignment throughout a simplified movie, without mutation."""
    if selected not in data['fits']:
        raise ValueError(f'Choose an available simplified alignment: global or local; got {selected!r}.')
    fixed=data['fits'][selected]
    result={**data,'fits':{**data['fits'],'global':fixed,'local':fixed}}
    result['alignment_caption']=f'{selected.title()} structural superposition'
    result['model_footer']=f'Predicted wild-type structures | Fixed {selected} alignment'
    result['alignment_backend']=f'Saved {selected} transform fixed throughout'
    return result


def generate_figures(config,root):
    writable_run(root)
    from PIL import Image
    from src.refined_animation import PresentationScene,reusable_geometry
    data=scene_data(config,root);cfg=animation_config(config,simplified=False);geometry=reusable_geometry(data,cfg)
    scene=PresentationScene(data,geometry,cfg);out=Path(root)/'figures';out.mkdir(exist_ok=True)
    paths=[]
    try:
        for name,t,preset in [('side_by_side',0,None),('global_superposition',12,'global_full'),('global_variant_closeup',22,'global_close')]+([('local_backbone_closeup_quantitative',30,'local_close')] if 'local' in data['fits'] else []):
            path=out/f'{name}.png';Image.fromarray(scene.frame(t,preset=preset)).save(path);paths.append(path)
    finally:scene.close()
    # Local alignment image from actual correspondences; no protein-specific text.
    import matplotlib.pyplot as plt
    al,_,site,_=align_sequences(data['proteins'],config);cols=np.flatnonzero((al.indices[0]>=site[0]-15)&(al.indices[0]<=site[0]+15))
    fig,ax=plt.subplots(figsize=(13,3));ax.axis('off');ax.text(0,.6,str(al[:,min(cols):max(cols)+1]),fontfamily='monospace',fontsize=14)
    path=out/'local_sequence_alignment.png';fig.savefig(path,dpi=180,bbox_inches='tight');plt.close(fig);paths.append(path)
    if 'local' in data['fits']:
        left=Image.open(out/'global_variant_closeup.png');right=Image.open(out/'local_backbone_closeup_quantitative.png')
        combined=Image.new('RGB',(left.width+right.width,max(left.height,right.height)))
        combined.paste(left,(0,0));combined.paste(right,(left.width,0))
        path=out/'global_vs_local.png';combined.save(path);paths.append(path)
    register_outputs(config,root,paths,'final_figures')
    return paths


def render_movie(config,root,preview=True,approved=False,path_override=None):
    writable_run(root)
    if not approved:raise PermissionError('Explicit rendering approval is required.')
    import imageio.v2 as imageio
    from tqdm.auto import tqdm
    from src.animation import validate_movie
    from src.refined_animation import PresentationScene,reusable_geometry
    from src.simple_presentation import SimpleScene
    simple=config['animation']['movie_type']=='simplified';data=scene_data(config,root)
    explicit=config.get('presentation_alignment')
    if explicit:data=fixed_simplified_scene_data(data,explicit)
    elif simple:data=fixed_simplified_scene_data(data,config['animation'].get('alignment_for_simplified','local'))
    elif 'local' not in data['fits']:raise ValueError('Detailed transition movie requires a validated local fit or an explicit fixed alignment.')
    cfg=animation_config(config,simple);resolution=tuple(config['animation'].get('preview_resolution',[960,540])) if preview else tuple(cfg.resolution)
    fps=config['animation'].get('preview_fps',15) if preview else cfg.fps
    out=Path(root)/'movies';out.mkdir(exist_ok=True)
    path=Path(path_override) if path_override is not None else out/f'{config["run_id"]}_{"preview" if preview else "final"}_{"simplified" if simple else "detailed"}.mp4'
    if path.parent.resolve()!=out.resolve():raise ValueError('Movie path override must stay in the run movies directory.')
    if path.exists():raise FileExistsError('Use a new run/export name; existing movie is preserved.')
    scene=(SimpleScene if simple else PresentationScene)(data,reusable_geometry(data,cfg),cfg,resolution)
    try:
        with imageio.get_writer(path,format='FFMPEG',fps=fps,codec='libx264',pixelformat='yuv420p',macro_block_size=1,
             output_params=['-crf','20' if preview else '17','-movflags','+faststart','-an']) as writer:
            for i in tqdm(range(round(cfg.duration*fps)),desc='Movie'):writer.append_data(scene.frame(i/fps))
    finally:scene.close()
    validation=validate_movie(path,resolution,fps,cfg.duration)
    if not preview and not config.get('_defer_registration'):register_outputs(config,root,[path],'approved_movies')
    return validation
