"""Versioning and archive behavior against isolated, synthetic run assets."""
import copy
import hashlib
import json
from pathlib import Path
import pytest
import yaml
from PIL import Image
from test_archive_utils import fixture_run
from src import yaml_workflow as workflow
from src.multisite_visualization import movie_output_name
from src.run_config import load_configuration,save_configuration
from src.visualization_outputs import current_bundle,load_manifest,validate_current
from src.archive_utils import readiness,plan_archive,create_archive,validate_archive

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

@pytest.fixture
def run(tmp_path,monkeypatch):
    root=fixture_run(tmp_path/'run');config=load_configuration(root/'config.json')
    config['animation'].update(preview_resolution=[64,64],preview_fps=2)
    save_configuration(root/'config.json',config)
    summary={'shared':{},'sites':[dict(human_site=10,human_aa='V',model_site=9,model_aa='E',status='candidate')]}
    (root/'analysis/summary.json').write_text(json.dumps(summary))
    (root/'analysis/global_transform.json').write_text('{"matrix": [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]}')
    (root/'decisions.json').write_text(json.dumps(dict(analyzed_sites=[10],selected_sites=[10],movie_mode='single',
        render_selection=dict(selected_sites=[10],movie_mode='single',alignment='global'),
        site_correspondence_approvals={'10':True},structural_fit_approvals={'10':'local:tm_align:5'},preview_review_approved=True)))
    (root/'resolved_config.yaml').write_text(yaml.safe_dump({'visualization':{}}))
    for name in ('decisions.json','resolved_config.yaml'):
        workflow._archive_role(root,root/name,'scientific_analysis','Synthetic YAML workflow metadata')
    calls={'figures':0,'preview':0,'final':0}
    def validate(path,resolution,fps,duration,write_metadata=True):
        result=dict(path=str(path),resolution=list(resolution),fps=fps,duration=duration)
        if write_metadata:Path(path).with_suffix('.validation.json').write_text(json.dumps(result))
        return result
    def figures(config,root,selected,mode,alignment):
        calls['figures']+=1
        paths=workflow._figure_paths(config,root,dict(selected_sites=selected,movie_mode=mode,alignment=alignment))
        for p in paths:
            p.parent.mkdir(exist_ok=True)
            if p.suffix=='.png':Image.new('RGB',(8,8),'red').save(p)
            else:p.write_bytes(b'vector fixture '*30)
        return paths
    def movie(config,root,selected,mode,alignment,preview=True,path_override=None):
        calls['preview' if preview else 'final']+=1
        path=Path(path_override) if path_override else root/'movies'/movie_output_name(config,mode,selected,alignment,preview)
        path.parent.mkdir(exist_ok=True);assert not path.exists();path.write_bytes(b'movie fixture'*100)
        return validate(path,config['animation']['preview_resolution'] if preview else config['animation']['resolution'],
            config['animation']['preview_fps'] if preview else config['animation']['fps'],22)
    monkeypatch.setattr(workflow,'generate_multisite_figures',figures)
    monkeypatch.setattr(workflow,'render_multisite_movie',movie)
    monkeypatch.setattr(workflow,'validate_movie',validate)
    return root,calls

def produce(root,**kw):return workflow.figures_and_preview(root,[10],'single','global',**kw)

def test_reuse_regeneration_approval_and_final_archive_consistency(run,tmp_path,monkeypatch):
    root,calls=run
    science=digest(root/'analysis/summary.json');config_science=load_configuration(root/'config.json')['structural']
    first=produce(root);workflow.render_final(root,preview_review_approved=True)
    before={p: digest(p) for p in (root/'movies').iterdir()}
    before.update({p:digest(p) for p in (root/'figures').iterdir()})
    original_approvals=json.loads((root/'decisions.json').read_text())
    assert readiness(root)['ready']
    produce(root);assert calls=={'figures':1,'preview':1,'final':1}
    assert json.loads((root/'decisions.json').read_text())['preview_review_approved'] is True
    result=produce(root,regenerate_figures=True,regenerate_preview=True)
    assert '__r002' in result['preview']['path']
    assert all('__r002' in p for p in result['figures'])
    assert all(digest(p)==value for p,value in before.items())
    decisions=json.loads((root/'decisions.json').read_text())
    assert not decisions['preview_review_approved']
    for key in ('site_correspondence_approvals','structural_fit_approvals'):
        assert decisions[key]==original_approvals[key]
    assert not readiness(root)['ready']  # An old final cannot satisfy a regenerated generation.
    with pytest.raises(PermissionError):workflow.render_final(root)
    workflow.render_final(root,preview_review_approved=True)
    current=current_bundle(root)
    assert '__r002' in current['final']['paths'][0]
    assert current['final']['preview_sha256']==current['preview']['sha256']
    assert validate_current(root,include_preview=True,require_final=True)==[]
    assert readiness(root)['ready'] and workflow.validate_project(root)['final_movies']==1
    workflow.render_final(root,preview_review_approved=True);assert calls['final']==2
    assert digest(root/'analysis/summary.json')==science
    assert load_configuration(root/'config.json')['structural']==config_science
    monkeypatch.setattr('src.archive_utils.check_movie',lambda p:{'synthetic':True})
    plan=plan_archive(root,tmp_path/'archives','versioned',include_source=False,include_notebook=False)
    assert not plan['ambiguous'] and plan['readiness']['ready']
    assert any(r['destination']==current['final']['paths'][0] and r['decision']=='copy' for r in plan['files'])
    assert any(r['destination']==current['preview']['paths'][0] and r['decision']=='exclude' for r in plan['files'])
    archive=create_archive(plan)
    assert validate_archive(archive,verify_imports=False,decode_movies=False)['valid']
    assert all(digest(p)==value for p,value in before.items())

@pytest.mark.parametrize('kind',['figures','preview'])
def test_independent_regeneration_and_restart(run,kind):
    root,calls=run;produce(root)
    old=copy.deepcopy(current_bundle(root));other='preview' if kind=='figures' else 'figures'
    produce(root,**{'regenerate_'+kind:True})
    now=current_bundle(root)
    assert now[other]==old[other] and now[kind]['version']==2
    produce(root);assert current_bundle(root)==now
    produce(root,**{'regenerate_'+kind:True});assert current_bundle(root)[kind]['version']==3

def test_provenance_warning_and_stale_renderer_final_block(run,monkeypatch):
    root,calls=run;produce(root)
    from src.visualization_outputs import renderer_provenance
    original=renderer_provenance();changed={**original,'source_sha256':'changed'}
    monkeypatch.setattr('src.visualization_outputs.renderer_provenance',lambda:changed)
    with pytest.warns(UserWarning,match='different renderer'):produce(root)
    assert calls['preview']==1
    with pytest.warns(UserWarning),pytest.raises(PermissionError,match='Renderer changed'):
        workflow.render_final(root,preview_review_approved=True)
    produce(root,regenerate_preview=True,make_figures=False)
    workflow.render_final(root,preview_review_approved=True);assert calls['final']==1

def test_missing_assets_and_tamper_are_not_silently_accepted(run):
    root,calls=run;produce(root)
    bundle=current_bundle(root);path=root/bundle['figures']['paths'][1];path.unlink()
    with pytest.raises(FileNotFoundError,match='incomplete'):produce(root)
    assert not readiness(root)['ready']
    with pytest.raises(ValueError,match='requires make_preview'):produce(root,make_preview=False,regenerate_preview=True)

def test_legacy_adoption_warns_without_rerendering_or_rewriting_sidecars(run):
    root,calls=run;produce(root);workflow.render_final(root,preview_review_approved=True)
    (root/'analysis/visualization_outputs.json').unlink()  # Synthetic legacy run has no provenance manifest.
    before={p:digest(p) for directory in ('figures','movies') for p in (root/directory).iterdir()}
    with pytest.warns(UserWarning,match='unknown renderer'):produce(root)
    assert calls=={'figures':1,'preview':1,'final':1}
    assert all(digest(p)==value for p,value in before.items())
    assert current_bundle(root)['preview']['renderer'] is None
    assert readiness(root)['ready']

def test_collision_skips_orphaned_revision_and_settings_are_frozen(run):
    root,calls=run;produce(root)
    from src.multisite_visualization import movie_output_name
    config=load_configuration(root/'config.json');orphan=root/'movies'/movie_output_name(
        {**config,'_visualization_revision':2},'single',[10],'global',True)
    orphan.write_bytes(b'preserved unfinished export')
    config['animation']['fps']=60;save_configuration(root/'config.json',config)
    # Default reuse preserves existing review settings; regeneration deliberately captures new settings.
    result=produce(root,make_figures=False,regenerate_preview=True)
    assert '__r003' in result['preview']['path'] and orphan.read_bytes()==b'preserved unfinished export'
    config['animation']['fps']=24;save_configuration(root/'config.json',config)
    workflow.render_final(root,preview_review_approved=True)
    assert current_bundle(root)['final']['settings']['animation']['fps']==60

def test_archive_can_explicitly_omit_final_movies(run,tmp_path,monkeypatch):
    root,_=run;produce(root);workflow.render_final(root,preview_review_approved=True)
    monkeypatch.setattr('src.archive_utils.check_movie',lambda p:{'synthetic':True})
    plan=plan_archive(root,tmp_path/'archive','no_movies',include_movies=False,include_source=False,include_notebook=False)
    archive=create_archive(plan)
    assert validate_archive(archive,verify_imports=False,decode_movies=False)['valid']

def test_active_readiness_detects_tampered_preview(run):
    root,_=run;produce(root);workflow.render_final(root,preview_review_approved=True)
    path=root/current_bundle(root)['preview']['paths'][0]
    path.write_bytes(b'changed preview')
    assert not readiness(root)['ready']
    assert any('checksum mismatch' in e for e in readiness(root)['missing'])

def test_switching_selections_restores_current_outputs_without_replacing_them(run):
    root,calls=run;produce(root);workflow.render_final(root,preview_review_approved=True)
    first=current_bundle(root)
    summary=json.loads((root/'analysis/summary.json').read_text())
    summary['sites'].append(dict(human_site=11,human_aa='V',model_site=12,model_aa='E',status='candidate'))
    (root/'analysis/summary.json').write_text(json.dumps(summary))
    decisions=json.loads((root/'decisions.json').read_text());decisions['site_correspondence_approvals']['11']=True
    (root/'decisions.json').write_text(json.dumps(decisions))
    workflow.figures_and_preview(root,[11],'single','global')
    produce(root);assert current_bundle(root)['preview']==first['preview']
    workflow.render_final(root,preview_review_approved=True)
    assert current_bundle(root)['final']==first['final'] and calls['final']==1
