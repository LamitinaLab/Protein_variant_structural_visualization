"""Approval provenance and rigid transitions for sequential local presentations."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation, Slerp

from src.multisite_visualization import MultiSiteScene, approved_local_fits, movie_duration, select_sites
from src.visualization_outputs import choice_key, validate_current
from src.yaml_workflow import choose_visualization
from src.yaml_config import resolve_yaml


def _run(tmp_path):
    root=tmp_path/'run';(root/'analysis/sites/H162/transforms').mkdir(parents=True)
    (root/'analysis/sites/V611/transforms').mkdir(parents=True)
    reports=[dict(human_site=162,human_aa='H',model_site=175,status='candidate',
                  local_methods={'consensus':[dict(window=15,valid=True)]}),
             dict(human_site=611,human_aa='V',model_site=768,status='candidate',
                  local_methods={'tm_align':[dict(window=15,valid=True)]})]
    (root/'analysis/summary.json').write_text(json.dumps({'sites':reports}))
    global_fit=np.eye(4);local_h=np.eye(4);local_v=np.eye(4)
    local_h[:3,:3]=Rotation.from_euler('z',60,degrees=True).as_matrix();local_h[:3,3]=[2,0,0]
    local_v[:3,:3]=Rotation.from_euler('y',-35,degrees=True).as_matrix();local_v[:3,3]=[0,3,0]
    (root/'analysis/global_transform.json').write_text(json.dumps({'matrix':global_fit.tolist()}))
    for name,matrix in [('H162/transforms/local_consensus_15.json',local_h),
                        ('V611/transforms/local_tm_align_15.json',local_v)]:
        (root/'analysis/sites'/name).write_text(json.dumps({'matrix':matrix.tolist()}))
    decisions=dict(site_correspondence_approvals={'162':True,'611':True},
                   structural_fit_approvals={'162':'local:consensus:15','611':'local:tm_align:15'})
    (root/'decisions.json').write_text(json.dumps(decisions))
    (root/'resolved_config.yaml').write_text('visualization: {}\n')
    config=dict(schema_version=1,animation={'movie_type':'simplified'},visualization={},
                final_figures=[],approved_movies=[])
    (root/'config.json').write_text(json.dumps(config))
    return root,config,global_fit,{162:local_h,611:local_v}


def test_approved_local_selection_freezes_exact_fit_ids_and_checksums(tmp_path):
    root,config,_,fits=_run(tmp_path)
    assert select_sites(config,root,[162,611],'sequential','approved_local')==([162,611],'sequential','approved_local')
    with pytest.raises(ValueError,match='sequential'):
        select_sites(config,root,[162],'single','approved_local')
    choice=choose_visualization(root,[162,611],'sequential','approved_local')
    assert choice['site_fits']==approved_local_fits(root,[162,611])
    assert [choice['site_fits'][str(n)]['identifier'] for n in (162,611)]==[
        'local:consensus:15','local:tm_align:15']
    for n,stem in [(162,'H162/transforms/local_consensus_15.json'),
                   (611,'V611/transforms/local_tm_align_15.json')]:
        assert choice['site_fits'][str(n)]['sha256']==hashlib.sha256(
            (root/'analysis/sites'/stem).read_bytes()).hexdigest()
    key=choice_key(choice)
    (root/'analysis/visualization_outputs.json').write_text(json.dumps(dict(
        current_choice=key,bundles={key:dict(choice=choice)})))
    assert validate_current(root)==[]
    path=root/'analysis/sites/H162/transforms/local_consensus_15.json'
    path.write_text(json.dumps({'matrix':fits[162].tolist(),'note':'changed'}))
    assert any('checksums changed' in error for error in validate_current(root))
    decisions=json.loads((root/'decisions.json').read_text())
    decisions['structural_fit_approvals'].pop('611')
    (root/'decisions.json').write_text(json.dumps(decisions))
    with pytest.raises(PermissionError,match='611'):
        select_sites(config,root,[162,611],'sequential','approved_local')


def test_approved_local_slerp_and_timeline_remain_rigid(tmp_path):
    root,_,global_fit,fits=_run(tmp_path)
    scene=object.__new__(MultiSiteScene)
    scene.selected=[162,611];scene.global_fit=global_fit;scene.local_fits=fits
    scene.fit_slerp={n:Slerp([0,1],Rotation.from_matrix(np.stack([
        global_fit[:3,:3],matrix[:3,:3]]))) for n,matrix in fits.items()}
    scene.basis=np.eye(3);scene.center=np.zeros(3);scene.overview_scale=40.;scene.close_scale=11.
    human=np.zeros((611,3));model=np.zeros((768,3))
    human[161]=[1,0,0];human[610]=[0,1,0];model[174]=[1,1,0];model[767]=[1,0,1]
    scene.proteins=({'ca':human},{'ca':model})
    scene.reports={162:{'model_site':175},611:{'model_site':768}}
    for n in (162,611):
        midpoint=scene._approved_fit(n,.5)
        assert np.allclose(midpoint[:3,:3].T@midpoint[:3,:3],np.eye(3),atol=1e-12)
        assert np.isclose(np.linalg.det(midpoint[:3,:3]),1)
        assert np.allclose(midpoint[:3,3],fits[n][:3,3]/2)
    for t in np.arange(0,33,.25):
        state=scene._approved_state(float(t));rotation=state['fit'][:3,:3]
        assert np.allclose(rotation.T@rotation,np.eye(3),atol=1e-12)
        assert np.isclose(np.linalg.det(rotation),1,atol=1e-12)
    for boundary in (13,17,21,23,26,28):
        before=scene._approved_state(boundary-1e-5)
        after=scene._approved_state(boundary+1e-5)
        assert np.linalg.norm(before['focus']-after['focus'])<.01
        assert abs(before['scale']-after['scale'])<.01
    assert 0<scene._approved_state(15)['mix']<1
    assert [(scene._approved_state(t)['current'],scene._approved_state(t)['stage']) for t in
            (15,18,22,24,27,29,32,33)]==[
            (162,'entering'),(162,'local'),(162,'returning'),(611,'global'),
            (611,'entering'),(611,'local'),(611,'local'),(611,'local')]
    assert scene._approved_state(32.9)['mix']==1
    assert movie_duration('sequential',2,'approved_local')==33
    assert movie_duration('sequential',3,'approved_local')==44
    assert movie_duration('sequential',2,'global')==29
    scene.selected=[162,300,611]
    scene.reports[300]={'model_site':300}
    scene.local_fits[300]=np.eye(4)
    scene.fit_slerp[300]=Slerp([0,1],Rotation.from_matrix(np.stack([np.eye(3),np.eye(3)])))
    assert scene._approved_state(31)['stage']=='local'
    assert scene._approved_state(36)['stage']=='global'
    assert scene._approved_state(43)['current']==611
    assert scene._approved_state(43)['stage']=='local'


def test_approved_local_yaml_requires_sequential_mode(tmp_path):
    path=tmp_path/'project.yaml'
    base='''human: {gene: Example, uniprot: Q8NI36}
model: {species: Example organism, gene: Model, uniprot: O62477}
variants: [N299S, A300V]
numbering: precursor
visualization: {mode: sequential, sites: all, alignment: approved_local}
'''
    path.write_text(base)
    _,config,_,_,_=resolve_yaml(path)
    assert config['visualization']['alignment']=='approved_local'
    path.write_text(base.replace('mode: sequential','mode: single').replace('N299S, A300V','N299S'))
    with pytest.raises(ValueError,match='approved_local requires sequential'):
        resolve_yaml(path)
