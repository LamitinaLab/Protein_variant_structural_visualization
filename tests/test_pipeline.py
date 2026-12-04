from copy import deepcopy
from pathlib import Path
import json
import numpy as np
import pytest
from src.run_config import configuration_template,validate_for_analysis,load_configuration
from src.pipeline import load_inputs,align_sequences,fit_pairs,scene_data,writable_run


def test_auto_mapping_supports_different_identities_from_relative_cache():
    cfg=load_configuration('pnpt1/config.json');cfg['variant']['model_candidate_residue']=None;cfg['variant']['expected_model_aa']=None
    proteins=load_inputs(cfg,Path('pnpt1'))
    _,table,site,stats=align_sequences(proteins,cfg)
    assert site==(641,614)
    assert proteins[0]['sequence'][site[0]]=='V' and proteins[1]['sequence'][site[1]]=='E'
    assert stats['identity_percent']==pytest.approx(43.07479224376731)
    pairs=table[['human_residue','worm_residue']].to_numpy(dtype=int)-1
    pairs=pairs[np.abs(pairs[:,0]-site[0])<=10]
    fit=fit_pairs(proteins,pairs,site,guard=2,atoms=('N','CA','C'),alternative=616)
    assert fit['fit']['fitted_atoms']==45
    assert fit['fit']['rmsd_A']==pytest.approx(.40792806809855386,abs=1e-9)
    assert fit['fit']['variant_ca_distance_A']==pytest.approx(.2721788098824567,abs=1e-9)


def test_scene_labels_are_configuration_driven():
    cfg=load_configuration('pnpt1/config.json');cfg['human']['name']='Reference example';cfg['model']['name']='Model example';cfg['model']['label_prefix']='Test organism'
    data=scene_data(cfg,'pnpt1')
    assert data['names']==('Reference example','Model example')
    assert data['residue_labels']==('Human V642','Test organism E615')


def test_empty_template_does_not_start_unknown_protein_analysis(tmp_path):
    cfg=configuration_template()
    with pytest.raises(ValueError,match='Complete the configuration'):validate_for_analysis(cfg)
    (tmp_path/'manifest.json').write_text('{}')
    with pytest.raises(PermissionError,match='immutable'):writable_run(tmp_path)
