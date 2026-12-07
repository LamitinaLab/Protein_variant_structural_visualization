"""Notebook checkpoints for the YAML-driven, site-aware workflow."""
from __future__ import annotations

import json
from pathlib import Path

from src.animation import validate_movie
from src.multisite_visualization import (generate_multisite_figures, movie_duration,
    render_multisite_movie, select_sites)
from src.run_config import load_configuration
from src.workflow import analyze, retrieve_inputs, review_science, _archive_role
from src.yaml_config import prepare_yaml_run


def open_project(config_file):
    root,config,summary=prepare_yaml_run(config_file)
    print('Interpreted project configuration:')
    print(json.dumps(summary,indent=2))
    return root,config,summary


def analyze_project(root,download_missing=True):
    """Run shared/per-site science and freeze derived correspondences in YAML."""
    summary=analyze(root,download_missing=download_missing)
    if 'sites' in summary:
        import yaml
        resolved=Path(root)/'resolved_config.yaml'
        snapshot=yaml.safe_load(resolved.read_text(encoding='utf-8'))
        snapshot['analyzed_site_correspondence']=[dict(
            human_residue=site.get('human_site'),human_aa=site.get('human_aa'),
            model_residue=site.get('model_site'),model_aa=site.get('model_aa'),
            status=site.get('status','resolved'),
            resolution_reason=site.get('resolution_reason'),
            correspondence_status=site.get('correspondence_status'),
            structural_support_status=site.get('structural_support_status'),
            reference_conservation_status=site.get('reference_conservation_status'),
            modeling_suitability=site.get('modeling_suitability'),
            sensitivity_exact_support=site.get('sensitivity_exact_support'),
            sensitivity_non_gap_support=site.get('sensitivity_non_gap_support'),
            evidence=site.get('evidence'),local_methods=site.get('local_methods'),
            global_CA_distance_A=site.get('global_CA_distance_A'),
            selected_local_fit=site.get('selected_local_fit')) for site in summary['sites']]
        snapshot['methodology']=summary.get('methodology')
        resolved.write_text(yaml.safe_dump(snapshot,sort_keys=False,allow_unicode=True),encoding='utf-8')
    return summary


def _decisions(root):
    path=Path(root)/'decisions.json'
    if not path.is_file():raise FileNotFoundError('No YAML decisions record. Run section 1 first.')
    return path,json.loads(path.read_text(encoding='utf-8'))


def approve_correspondences(root,approved_sites,local_approvals=None):
    """Record explicit per-site approval after the user inspects scientific evidence."""
    path,decisions=_decisions(root)
    summary=json.loads((Path(root)/'analysis/summary.json').read_text(encoding='utf-8'))
    reports={r['human_site']:r for r in summary['sites']}
    approved=list(approved_sites)
    if len(approved)!=len(set(approved)) or any(x not in reports for x in approved):
        raise ValueError(f'APPROVED_SITES must contain unique analyzed human positions from {list(reports)}.')
    unresolved=[n for n,r in reports.items() if r.get('status')=='unresolved']
    blocked=[n for n in approved if n in unresolved]
    if blocked:
        raise ValueError(f'Cannot approve unresolved correspondences: {blocked}. Review sequence and structural evidence first.')
    decisions['site_correspondence_approvals']={str(n):n in approved for n in reports}
    from src.evidence import load_transform
    transforms={}
    for n,alignment in (local_approvals or {}).items():
        n=int(n)
        if n not in approved:raise ValueError('Approve positional correspondence before a local/domain transformation.')
        if alignment=='global':raise ValueError('Global views need only positional approval.')
        load_transform(root,reports[n],alignment)
        transforms[str(n)]=alignment
    decisions['structural_fit_approvals']=transforms
    decisions['scientific_review_approved']=len(approved)==len(reports)
    path.write_text(json.dumps(decisions,indent=2),encoding='utf-8')
    import yaml
    resolved=Path(root)/'resolved_config.yaml'
    snapshot=yaml.safe_load(resolved.read_text(encoding='utf-8'))
    snapshot['scientific_decisions']=dict(site_correspondence_approvals=decisions['site_correspondence_approvals'],structural_fit_approvals=transforms)
    resolved.write_text(yaml.safe_dump(snapshot,sort_keys=False,allow_unicode=True),encoding='utf-8')
    print('Approved sites:',approved,'of',list(reports))
    if len(approved)<len(reports):print('Unapproved sites remain available for review and cannot be rendered.')
    return decisions


def choose_visualization(root,selected_sites='all',mode='auto',alignment='auto'):
    root=Path(root);config=load_configuration(root/'config.json')
    selected,mode,alignment=select_sites(config,root,selected_sites,mode,alignment)
    if config['animation']['movie_type']=='detailed' and mode!='single':
        raise ValueError('Detailed methodology movie requires one selected site.')
    path,decisions=_decisions(root)
    missing=[n for n in selected if not decisions.get('site_correspondence_approvals',{}).get(str(n))]
    if missing:raise PermissionError(f'Review and approve correspondences for sites {missing} in section 4 before rendering.')
    if alignment not in ('global','approved_local'):
        missing=[n for n in selected if decisions.get('structural_fit_approvals',{}).get(str(n))!=alignment]
        if missing:raise PermissionError(f'Explicitly approve the {alignment} transformation for sites {missing}.')
    previous=decisions.get('render_selection')
    choice=dict(selected_sites=selected,movie_mode=mode,alignment=alignment)
    if alignment=='approved_local':
        from src.multisite_visualization import approved_local_fits
        choice['site_fits']=approved_local_fits(root,selected)
    if previous and previous!=choice and any((root/'movies').glob('*.mp4')):
        print('New visualization selection recorded. Existing movies retain their distinct filenames and are preserved.')
    history=decisions.setdefault('visualization_history',[])
    if choice not in history:history.append(choice)
    decisions.update(selected_sites=selected,movie_mode=mode,alignment=alignment,render_selection=choice)
    if previous!=choice:decisions['preview_review_approved']=False
    path.write_text(json.dumps(decisions,indent=2),encoding='utf-8')
    import yaml
    resolved=root/'resolved_config.yaml'
    snapshot=yaml.safe_load(resolved.read_text(encoding='utf-8'))
    snapshot['visualization'].update(mode=mode,selected_sites=selected,alignment=alignment)
    snapshot['scientific_decisions']=dict(site_correspondence_approvals=decisions['site_correspondence_approvals'],
        structural_fit_approvals=decisions.get('structural_fit_approvals',{}))
    resolved.write_text(yaml.safe_dump(snapshot,sort_keys=False,allow_unicode=True),encoding='utf-8')
    duration=(sum(config['animation']['detailed_phases']) if config['animation']['movie_type']=='detailed'
        else movie_duration(mode,len(selected),alignment))
    print('Visualization:',choice,'| duration:',duration,'seconds')
    return choice


def _figure_paths(config,root,choice):
    from src.multisite_visualization import _filename
    mode=choice['movie_mode'];alignment=choice['alignment'];selected=choice['selected_sites']
    paths=[Path(root)/'figures'/_filename(config,f'{mode}_{alignment}',selected,'overview','png')]
    for n in selected:
        paths.append(Path(root)/'figures'/_filename(config,f'{mode}_{alignment}',selected,f'closeup_{n}','png'))
        paths.extend(Path(root)/'figures'/_filename(config,f'{mode}_{alignment}',selected,f'sequence_{n}',s) for s in ('png','svg','pdf'))
    return paths


def _unused_version(config,paths,minimum):
    revision=minimum
    while True:
        settings={**config,'_visualization_revision':revision,'_defer_registration':True}
        candidates=paths(settings)
        if not any(p.exists() or p.with_suffix('.validation.json').exists() for p in candidates):return settings,revision
        revision+=1


def _publish_visualization(root,manifest,key,bundle,changed):
    from src.visualization_outputs import save_manifest
    from src.run_config import save_configuration
    root=Path(root);config=load_configuration(root/'config.json')
    previous=config.get('final_figures',[])+config.get('approved_movies',[])
    figures=(bundle.get('figures') or {}).get('paths',[])
    movies=[p for p in (bundle.get('final') or {}).get('paths',[]) if p.endswith('.mp4')]
    for rel in previous:
        if rel not in figures+movies:_archive_role(root,root/rel,'historical_visualization','Preserved superseded visualization output')
    config['final_figures']=figures;config['approved_movies']=movies
    save_configuration(root/'config.json',config)
    for rel in figures:_archive_role(root,root/rel,'final_figure','Current presentation figure')
    for kind in ('preview','final'):
        for rel in (bundle.get(kind) or {}).get('paths',[]):
            _archive_role(root,root/rel,'preview_movie' if kind=='preview' else ('approved_movie' if rel.endswith('.mp4') else 'scientific_analysis'),
                          'Current visualization '+kind)
    manifest['current_choice']=key;manifest['bundles'][key]=bundle;save_manifest(root,manifest)
    path,decisions=_decisions(root)
    decisions['current_visualization']=dict(choice_key=key,**bundle)
    if changed:decisions['preview_review_approved']=False
    path.write_text(json.dumps(decisions,indent=2),encoding='utf-8')
    import yaml
    resolved=root/'resolved_config.yaml';snapshot=yaml.safe_load(resolved.read_text())
    snapshot['current_visualization']=decisions['current_visualization']
    resolved.write_text(yaml.safe_dump(snapshot,sort_keys=False,allow_unicode=True),encoding='utf-8')


def figures_and_preview(root,selected_sites='all',mode='auto',alignment='auto',make_figures=True,make_preview=True,
                        regenerate_figures=False,regenerate_preview=False):
    """Reuse by default; explicit regeneration creates immutable numbered outputs."""
    if regenerate_figures and not make_figures:raise ValueError('regenerate_figures requires make_figures=True.')
    if regenerate_preview and not make_preview:raise ValueError('regenerate_preview requires make_preview=True.')
    from copy import deepcopy
    from src.visualization_outputs import (load_manifest,choice_key,renderer_provenance,asset_record,warn_renderer)
    root=Path(root);choice=choose_visualization(root,selected_sites,mode,alignment)
    config=load_configuration(root/'config.json');selected=choice['selected_sites'];mode=choice['movie_mode'];alignment=choice['alignment']
    outputs={};manifest=load_manifest(root);key=choice_key(choice)
    bundle=deepcopy(manifest['bundles'].get(key,dict(choice=choice,generation=0)))
    before=deepcopy(bundle);renderer=renderer_provenance();changed=False
    from src.multisite_visualization import _filename,movie_output_name
    if make_figures:
        record=bundle.get('figures')
        expected=[root/p for p in record['paths']] if record else _figure_paths(config,root,choice)
        if expected[0].exists() and not regenerate_figures:
            print('Reusing existing figure package:',root/'figures')
            missing=[p for p in expected if not p.is_file()]
            if missing:raise FileNotFoundError(f'Existing figure package is incomplete: {missing}. Files were preserved.')
            outputs['figures']=[str(p) for p in expected]
            warn_renderer(record,renderer)
            if not record:bundle['figures']=asset_record(root,expected,1,None,config)
        else:
            if record and not regenerate_figures:raise FileNotFoundError('Current figure package is missing. Request regeneration explicitly.')
            settings,revision=_unused_version(config,lambda c:_figure_paths(c,root,choice),
                record['version']+1 if record else (2 if any(p.exists() for p in expected) else 1))
            generated=generate_multisite_figures(settings,root,selected,mode,alignment)
            bundle['figures']=asset_record(root,generated,revision,renderer,config);changed=True
            outputs['figures']=[str(p) for p in generated]
    if make_preview:
        record=bundle.get('preview')
        path=root/record['paths'][0] if record else root/'movies'/movie_output_name(config,mode,selected,alignment,True)
        a=config['animation'];duration=sum(a['detailed_phases']) if a['movie_type']=='detailed' else movie_duration(mode,len(selected),alignment)
        if path.exists() and not regenerate_preview:
            saved_animation=((record or {}).get('settings') or {}).get('animation',a)
            saved_duration=sum(saved_animation['detailed_phases']) if saved_animation['movie_type']=='detailed' else movie_duration(mode,len(selected),alignment)
            outputs['preview']=validate_movie(path,tuple(saved_animation['preview_resolution']),saved_animation['preview_fps'],saved_duration,write_metadata=False)
            warn_renderer(record,renderer)
        else:
            if record and not regenerate_preview:raise FileNotFoundError('Current preview is missing. Request regeneration explicitly.')
            settings,revision=_unused_version(config,lambda c:[root/'movies'/movie_output_name(c,mode,selected,alignment,True)],
                record['version']+1 if record else (2 if path.exists() else 1))
            path=root/'movies'/movie_output_name(settings,mode,selected,alignment,True)
            if a['movie_type']=='detailed':
                from src.pipeline import render_movie
                settings.update(presentation_site=selected[0],presentation_alignment=alignment)
                outputs['preview']=render_movie(settings,root,preview=True,approved=True,path_override=path)
            else:outputs['preview']=render_multisite_movie(settings,root,selected,mode,alignment,preview=True)
            bundle['preview']=asset_record(root,[path]+([path.with_suffix('.validation.json')] if path.with_suffix('.validation.json').exists() else []),revision,renderer,config)
            changed=True
        if not bundle.get('preview'):
            bundle['preview']=asset_record(root,[path]+([path.with_suffix('.validation.json')] if path.with_suffix('.validation.json').exists() else []),1,None,config)
        _archive_role(root,path,'preview_movie','Review asset excluded from archive')
        if path.with_suffix('.validation.json').exists():
            _archive_role(root,path.with_suffix('.validation.json'),'preview_movie','Preview validation sidecar')
    if not changed and 'final' not in bundle and bundle.get('preview'):
        final=root/'movies'/movie_output_name(config,mode,selected,alignment,False)
        if final.relative_to(root).as_posix() in config.get('approved_movies',[]) and final.is_file() and final.with_suffix('.validation.json').is_file():
            bundle['final']=asset_record(root,[final,final.with_suffix('.validation.json')],1,None,config)
            bundle['final'].update(generation=bundle['generation'],preview_sha256=bundle['preview']['sha256'])
            bundle['requires_final']=True
    if changed:
        manifest.setdefault('history',[]).append(dict(choice_key=key,**before))
        if bundle.get('final') or config.get('approved_movies'):bundle['requires_final']=True
        bundle['generation']=bundle.get('generation',0)+1;bundle.pop('final',None)
    if make_figures or make_preview:_publish_visualization(root,manifest,key,bundle,changed)
    print('Review figures and preview before enabling final rendering:',root/'figures',root/'movies')
    return outputs


def render_final(root,preview_review_approved=False):
    if not preview_review_approved:raise PermissionError('Set PREVIEW_REVIEW_APPROVED=True in section 6 after reviewing the preview.')
    root=Path(root);path,decisions=_decisions(root);choice=decisions.get('render_selection')
    if not choice:raise ValueError('Run section 5 to select sites and generate a preview first.')
    config=load_configuration(root/'config.json')
    from src.visualization_outputs import current_bundle
    if current_bundle(root):return _render_current_final(root,config,choice)
    from src.multisite_visualization import movie_output_name
    selected=choice['selected_sites'];mode=choice['movie_mode'];alignment=choice['alignment']
    preview=root/'movies'/movie_output_name(config,mode,selected,alignment,True)
    if not preview.is_file():raise FileNotFoundError(f'Preview missing: {preview}')
    final=root/'movies'/movie_output_name(config,mode,selected,alignment,False)
    a=config['animation'];duration=sum(a['detailed_phases']) if a['movie_type']=='detailed' else movie_duration(mode,len(selected),alignment)
    if final.exists():
        result=validate_movie(final,tuple(a['resolution']),a['fps'],duration,write_metadata=False)
    elif a['movie_type']=='detailed':
        from src.pipeline import render_movie
        config['presentation_site']=selected[0]
        config['presentation_alignment']=alignment
        result=render_movie(config,root,preview=False,approved=True,path_override=final)
    else:result=render_multisite_movie(config,root,selected,mode,alignment,preview=False)
    decisions['preview_review_approved']=True
    exports=decisions.setdefault('approved_exports',{})
    exports[final.relative_to(root).as_posix()]=choice
    path.write_text(json.dumps(decisions,indent=2),encoding='utf-8')
    import yaml
    resolved=root/'resolved_config.yaml';snapshot=yaml.safe_load(resolved.read_text(encoding='utf-8'))
    snapshot['visualization_history']=decisions.get('visualization_history',[])
    snapshot['approved_exports']=exports
    resolved.write_text(yaml.safe_dump(snapshot,sort_keys=False,allow_unicode=True),encoding='utf-8')
    return result


def _render_current_final(root,config,choice):
    from copy import deepcopy
    from src.visualization_outputs import (load_manifest,choice_key,renderer_provenance,
        asset_record,warn_renderer,validate_current)
    from src.multisite_visualization import movie_output_name
    from src.pipeline import register_outputs
    manifest=load_manifest(root);key=choice_key(choice)
    if key!=manifest.get('current_choice'):raise ValueError('Select the current visualization in Section 5 first.')
    bundle=deepcopy(manifest['bundles'][key]);preview=bundle.get('preview')
    if not preview:raise FileNotFoundError('Generate a preview for the current selection first.')
    errors=[e for e in validate_current(root,include_preview=True) if e!='Current preview has not been approved']
    if errors:raise ValueError('; '.join(errors))
    renderer=renderer_provenance();warn_renderer(preview,renderer)
    known=preview.get('renderer')
    if not bundle.get('final') and known and (known['version']!=renderer['version'] or known['source_sha256']!=renderer['source_sha256']):
        raise PermissionError('Renderer changed since the current preview. Regenerate and review the preview before final rendering.')
    settings={**config,**(preview.get('settings') or {}),'_defer_registration':True}
    selected=choice['selected_sites'];mode=choice['movie_mode'];alignment=choice['alignment']
    a=settings['animation'];duration=sum(a['detailed_phases']) if a['movie_type']=='detailed' else movie_duration(mode,len(selected),alignment)
    if bundle.get('final'):
        final=root/bundle['final']['paths'][0]
        result=validate_movie(final,tuple(a['resolution']),a['fps'],duration,write_metadata=False)
    else:
        settings,revision=_unused_version(settings,lambda c:[root/'movies'/movie_output_name(c,mode,selected,alignment,False)],
            max(1,bundle.get('generation',1)))
        final=root/'movies'/movie_output_name(settings,mode,selected,alignment,False)
        if a['movie_type']=='detailed':
            from src.pipeline import render_movie
            settings.update(presentation_site=selected[0],presentation_alignment=alignment)
            result=render_movie(settings,root,preview=False,approved=True,path_override=final)
        else:result=render_multisite_movie(settings,root,selected,mode,alignment,preview=False)
        register_outputs(config,root,[final],'approved_movies')
        bundle['final']=asset_record(root,[final,final.with_suffix('.validation.json')],revision,renderer,settings)
        bundle['final'].update(generation=bundle['generation'],preview_sha256=preview['sha256'])
        bundle['requires_final']=True
    _publish_visualization(root,manifest,key,bundle,False)
    path,decisions=_decisions(root);decisions['preview_review_approved']=True
    decisions.setdefault('approved_exports',{})[final.relative_to(root).as_posix()]=dict(**choice,
        preview_path=preview['paths'][0],generation=bundle['generation'],renderer=bundle['final']['renderer'])
    path.write_text(json.dumps(decisions,indent=2),encoding='utf-8')
    import yaml
    resolved=root/'resolved_config.yaml';snapshot=yaml.safe_load(resolved.read_text())
    snapshot['approved_exports']=decisions['approved_exports']
    resolved.write_text(yaml.safe_dump(snapshot,sort_keys=False,allow_unicode=True),encoding='utf-8')
    return result


def validate_project(root):
    root=Path(root);config=load_configuration(root/'config.json');summary=root/'analysis/summary.json'
    if not summary.is_file():raise FileNotFoundError('Run section 3 scientific analysis first.')
    from src.visualization_outputs import validate_current
    errors=validate_current(root,include_preview=True,require_final=True)
    if errors:raise ValueError('; '.join(errors))
    from PIL import Image
    figures=[root/p for p in config.get('final_figures',[])];movies=[root/p for p in config.get('approved_movies',[])]
    missing=[str(p) for p in figures+movies if not p.is_file()]
    if missing:raise FileNotFoundError('Missing registered outputs: '+', '.join(missing))
    for figure in figures:
        if figure.suffix.lower()=='.png':
            with Image.open(figure) as image:image.verify()
        elif figure.suffix.lower()=='.pdf' and figure.stat().st_size<100:raise ValueError(f'Invalid PDF: {figure}')
    checks=[]
    decisions=_decisions(root)[1]
    for movie in movies:
        sidecar=movie.with_suffix('.validation.json')
        if not sidecar.is_file():raise FileNotFoundError(f'Movie validation sidecar missing: {sidecar}')
        saved=json.loads(sidecar.read_text(encoding='utf-8'))
        checks.append(validate_movie(movie,tuple(saved['resolution']),saved['fps'],saved['duration'],write_metadata=False))
    report=dict(run=str(root),sites=decisions['analyzed_sites'],approved=decisions['site_correspondence_approvals'],
        selected=decisions['selected_sites'],mode=decisions['movie_mode'],figures=len(figures),final_movies=len(movies),movie_checks=checks)
    print('Validation complete. Open archive_manager.ipynb after final visual approval.')
    return report
