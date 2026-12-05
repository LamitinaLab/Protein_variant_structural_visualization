"""Evidence and transform approvals must not be inferred from favorable RMSD."""
import json
import shutil
from pathlib import Path
import numpy as np
import pytest
import yaml
from src.methodology import VERSION,check_resume
from src.multisite import _local_fit,LocalFitError,_unresolved_report,run_multisite_analysis
from src.pipeline import run_analysis,scene_data,load_inputs
from src.run_config import load_configuration
from src.multisite_visualization import select_sites
from src.yaml_workflow import approve_correspondences,choose_visualization
from test_generic_model import _synthetic_proteins,_local_settings

def test_register_discrepancy_and_structural_correspondence():
    proteins=_synthetic_proteins(n=24)
    p=np.array([[i,i] for i in range(3,20)])
    sequence=p.copy();sequence[sequence[:,0]>13,1]+=4
    with pytest.raises(LocalFitError):_local_fit(proteins,sequence,(11,11),_local_settings(),10)
    fit=_local_fit(proteins,p,(11,11),_local_settings(),10)['fit']
    assert fit['retained_flank_left']>=2 and fit['retained_flank_right']>=2
    assert fit['held_out_target_CA_distance_A']<.01
    assert fit['history'] and fit['retention_fraction']==1

def test_known_identity_and_agreement_preserved_without_local_fit():
    report=_unresolved_report({},1,{'sequence':'R','plddt':[95.]},model_site=2,model_aa='R',independent_model_site=2)
    assert report['identity_conserved'] is True and report['sequence_and_structure_agree'] is True

def test_global_only_approval_and_weak_evidence_remains_explicit(tmp_path):
    (tmp_path/'analysis').mkdir()
    report=dict(human_site=10,human_aa='R',model_site=11,status='candidate',
                review_flags=['Sequence sensitivity is not unanimous.'],selected_local_fit=None)
    (tmp_path/'analysis/summary.json').write_text(json.dumps({'sites':[report]}))
    (tmp_path/'analysis/global_transform.json').write_text(json.dumps({'matrix':np.eye(4).tolist()}))
    (tmp_path/'decisions.json').write_text('{}');(tmp_path/'resolved_config.yaml').write_text('visualization: {}')
    (tmp_path/'config.json').write_text(json.dumps(dict(schema_version=1,animation={'movie_type':'simplified'})))
    assert select_sites({},tmp_path,[10],'single','global')[-1]=='global'
    with pytest.raises(PermissionError):choose_visualization(tmp_path,[10],alignment='global')
    approved=approve_correspondences(tmp_path,[10])
    assert approved['structural_fit_approvals']=={}
    assert choose_visualization(tmp_path,[10],alignment='global')['alignment']=='global'
    with pytest.raises(ValueError):select_sites({},tmp_path,[10],alignment='local:tm_align:5')
    assert json.loads((tmp_path/'analysis/summary.json').read_text())['sites'][0]['review_flags']

def test_common_json_yaml_engine_and_global_scene_without_local(tmp_path):
    cfg=load_configuration('wdr36/config.json');roots=[];summaries=[]
    for name in ['json','yaml']:
        root=tmp_path/name;root.mkdir();shutil.copytree('wdr36/structures',root/'structures')
        settings={**cfg,**({'yaml_schema':2} if name=='yaml' else {})}
        result=(run_analysis if name=='json' else run_multisite_analysis)(settings,root,fetch=False)
        roots.append(root);summaries.append(result)
    a,b=summaries
    assert a['sites']==b['sites'] and a['shared']==b['shared']
    assert a['methodology']['version']==VERSION
    cfg['presentation_alignment']='global'
    for p in (roots[0]/'analysis/sites/N299/transforms').glob('local*.json'):p.unlink()
    assert 'local' not in scene_data(cfg,roots[0])['fits']
    with pytest.raises(ValueError,match='methodology'):check_resume({})
    check_resume(a)
