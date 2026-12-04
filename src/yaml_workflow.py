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
        snapshot['analyzed_site_correspondence']=[dict(human_residue=site['human_site'],
            human_aa=site['human_aa'],model_residue=site['model_site'],model_aa=site['model_aa'],
            global_CA_distance_A=site['global_CA_distance_A'],
            selected_local_fit=site['selected_local_fit']) for site in summary['sites']]
        resolved.write_text(yaml.safe_dump(snapshot,sort_keys=False,allow_unicode=True),encoding='utf-8')
    return summary


def _decisions(root):
    path=Path(root)/'decisions.json'
    if not path.is_file():raise FileNotFoundError('No YAML decisions record. Run section 1 first.')
    return path,json.loads(path.read_text(encoding='utf-8'))


def approve_correspondences(root,approved_sites):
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
    decisions['scientific_review_approved']=len(approved)==len(reports)
    path.write_text(json.dumps(decisions,indent=2),encoding='utf-8')
    import yaml
    resolved=Path(root)/'resolved_config.yaml'
    snapshot=yaml.safe_load(resolved.read_text(encoding='utf-8'))
    snapshot['scientific_decisions']=dict(site_correspondence_approvals=decisions['site_correspondence_approvals'])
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
    previous=decisions.get('render_selection')
    choice=dict(selected_sites=selected,movie_mode=mode,alignment=alignment)
    if previous and previous!=choice and any((root/'movies').glob('*.mp4')):
        print('New visualization selection recorded. Existing movies retain their distinct filenames and are preserved.')
    history=decisions.setdefault('visualization_history',[])
    if choice not in history:history.append(choice)
    decisions.update(selected_sites=selected,movie_mode=mode,alignment=alignment,render_selection=choice)
    decisions['preview_review_approved']=False
    path.write_text(json.dumps(decisions,indent=2),encoding='utf-8')
    import yaml
    resolved=root/'resolved_config.yaml'
    snapshot=yaml.safe_load(resolved.read_text(encoding='utf-8'))
    snapshot['visualization'].update(mode=mode,selected_sites=selected,alignment=alignment)
    snapshot['scientific_decisions']=dict(site_correspondence_approvals=decisions['site_correspondence_approvals'])
    resolved.write_text(yaml.safe_dump(snapshot,sort_keys=False,allow_unicode=True),encoding='utf-8')
    duration=(sum(config['animation']['detailed_phases']) if config['animation']['movie_type']=='detailed'
        else movie_duration(mode,len(selected)))
    print('Visualization:',choice,'| duration:',duration,'seconds')
    return choice


def figures_and_preview(root,selected_sites='all',mode='auto',alignment='auto',make_figures=True,make_preview=True):
    root=Path(root);choice=choose_visualization(root,selected_sites,mode,alignment)
    config=load_configuration(root/'config.json');selected=choice['selected_sites'];mode=choice['movie_mode'];alignment=choice['alignment']
    outputs={}
    from src.multisite_visualization import _filename,movie_output_name
    if make_figures:
        first=root/'figures'/_filename(config,f'{mode}_{alignment}',selected,'overview','png')
        if first.exists():
            print('Reusing existing figure package:',root/'figures')
            expected=[first]
            for n in selected:
                expected.append(root/'figures'/_filename(config,f'{mode}_{alignment}',selected,f'closeup_{n}','png'))
                expected.extend(root/'figures'/_filename(config,f'{mode}_{alignment}',selected,f'sequence_{n}',suffix)
                    for suffix in ('png','svg','pdf'))
            missing=[p for p in expected if not p.is_file()]
            if missing:raise FileNotFoundError(f'Existing figure package is incomplete: {missing}. Files were preserved.')
            outputs['figures']=[str(p) for p in expected]
        else:
            outputs['figures']=[str(p) for p in generate_multisite_figures(config,root,selected,mode,alignment)]
    if make_preview:
        path=root/'movies'/movie_output_name(config,mode,selected,alignment,True)
        a=config['animation'];duration=sum(a['detailed_phases']) if a['movie_type']=='detailed' else movie_duration(mode,len(selected))
        if path.exists():
            outputs['preview']=validate_movie(path,tuple(a['preview_resolution']),a['preview_fps'],duration)
        elif a['movie_type']=='detailed':
            from src.pipeline import render_movie
            config['presentation_site']=selected[0]
            outputs['preview']=render_movie(config,root,preview=True,approved=True,path_override=path)
        else:outputs['preview']=render_multisite_movie(config,root,selected,mode,alignment,preview=True)
        _archive_role(root,path,'preview_movie','Review asset excluded from archive')
        if path.with_suffix('.validation.json').exists():
            _archive_role(root,path.with_suffix('.validation.json'),'preview_movie','Preview validation sidecar')
    print('Review figures and preview before enabling final rendering:',root/'figures',root/'movies')
    return outputs


def render_final(root,preview_review_approved=False):
    if not preview_review_approved:raise PermissionError('Set PREVIEW_REVIEW_APPROVED=True in section 6 after reviewing the preview.')
    root=Path(root);path,decisions=_decisions(root);choice=decisions.get('render_selection')
    if not choice:raise ValueError('Run section 5 to select sites and generate a preview first.')
    config=load_configuration(root/'config.json')
    from src.multisite_visualization import movie_output_name
    selected=choice['selected_sites'];mode=choice['movie_mode'];alignment=choice['alignment']
    preview=root/'movies'/movie_output_name(config,mode,selected,alignment,True)
    if not preview.is_file():raise FileNotFoundError(f'Preview missing: {preview}')
    final=root/'movies'/movie_output_name(config,mode,selected,alignment,False)
    a=config['animation'];duration=sum(a['detailed_phases']) if a['movie_type']=='detailed' else movie_duration(mode,len(selected))
    if final.exists():
        result=validate_movie(final,tuple(a['resolution']),a['fps'],duration)
    elif a['movie_type']=='detailed':
        from src.pipeline import render_movie
        config['presentation_site']=selected[0]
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


def validate_project(root):
    root=Path(root);config=load_configuration(root/'config.json');summary=root/'analysis/summary.json'
    if not summary.is_file():raise FileNotFoundError('Run section 3 scientific analysis first.')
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
        checks.append(validate_movie(movie,tuple(saved['resolution']),saved['fps'],saved['duration']))
    report=dict(run=str(root),sites=decisions['analyzed_sites'],approved=decisions['site_correspondence_approvals'],
        selected=decisions['selected_sites'],mode=decisions['movie_mode'],figures=len(figures),final_movies=len(movies),movie_checks=checks)
    print('Validation complete. Open archive_manager.ipynb after final visual approval.')
    return report
