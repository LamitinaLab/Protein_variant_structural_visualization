"""Multi-site and general side-chain checks use frozen fixtures, never active runs."""
import copy
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from src.multisite import run_multisite_analysis
from src.pipeline import load_inputs, scene_data
from src.run_config import analysis_sites, load_configuration, site_substitutions
from src.sidechain_environment import arginine_atom_separations, residue_environment


def test_multisite_configuration_is_backward_compatible():
    config=load_configuration('wdr36/config.json')
    assert len(analysis_sites(config))==1
    config['variants']=[dict(human_residue=299,expected_human_aa='N'),
                        dict(human_residue=300,expected_human_aa='A')]
    assert len(analysis_sites(config))==2
    config['variants'][1]['human_residue']=299
    with pytest.raises(ValueError,match='Duplicate'):
        analysis_sites(config)


def test_multiple_alternates_share_one_reference_site():
    config=load_configuration('wdr36/config.json')
    site=dict(human_residue=299,expected_human_aa='N',expected_model_aa='N',
        substitutions=[dict(human_alt='S',model_alt='S'),dict(human_alt='C',model_alt='C')])
    config['variants']=[site]
    assert len(analysis_sites(config))==1
    assert [x['human_alt'] for x in site_substitutions(site)]==['S','C']
    site['substitutions'].append(dict(human_alt='S',model_alt='S'))
    with pytest.raises(ValueError,match='Duplicate alternate'):
        analysis_sites(config)
    legacy=dict(human_residue=299,expected_human_aa='N',alternate_human_aa='S')
    assert site_substitutions(legacy)==[dict(human_alt='S')]


def test_multisite_analysis_shares_inputs_and_writes_independent_sites(tmp_path,monkeypatch):
    root=tmp_path/'run';(root/'structures').mkdir(parents=True)
    for source in Path('wdr36/structures').iterdir():shutil.copy2(source,root/'structures'/source.name)
    config=load_configuration('wdr36/config.json')
    h,w=load_inputs(config,root)
    config['variants']=[dict(human_residue=299,expected_human_aa='N'),
        dict(human_residue=300,expected_human_aa=h['sequence'][299])]
    config['structural']['domains']=None
    from src import multisite
    original=multisite.load_inputs;calls=[]
    def counted(*args,**kwargs):
        calls.append(1)
        return original(*args,**kwargs)
    monkeypatch.setattr(multisite,'load_inputs',counted)
    result=run_multisite_analysis(config,root,fetch=False)
    assert len(calls)==1
    assert len(result['sites'])==2
    assert result['shared']['sensitivity_settings']==18
    assert (root/'analysis/global_transform.json').is_file()
    assert len(list((root/'analysis/sites').glob('*/summary.json')))==2
    assert {s['human_site'] for s in result['sites']}=={299,300}
    with pytest.raises(ValueError,match='presentation_site'):
        scene_data(config,root)
    config['presentation_site']=299
    assert scene_data(config,root)['site'][0]==298


def test_general_sidechain_environment_and_arg_symmetry():
    config=load_configuration('wdr36/config.json')
    h,w=load_inputs(config,Path('wdr36'))
    result=residue_environment(h,299)
    assert result['aa']=='N' and result['relative_sasa']>=0
    assert result['contacts_4_A']
    index=next(i for i,r in enumerate(h['residues']) if r.resname=='ARG' and
        all(atom in r for atom in ('NH1','NH2')))
    fixed=h['residues'][index]
    mobile=copy.deepcopy(fixed)
    first=mobile['NH1'].coord.copy();second=mobile['NH2'].coord.copy()
    mobile['NH1'].coord=second;mobile['NH2'].coord=first
    distances=arginine_atom_separations(fixed,mobile,np.eye(4))
    assert distances['guanidinium_assignment']=='swapped'
    assert max(distances['terminal_N_distances_A'].values())<1e-6


def test_glycine_environment_uses_backbone_reference_and_unavailable_sidechain_metrics():
    """Frozen WDR36 structures exercise glycine on both protein sides."""
    config=load_configuration('wdr36/config.json')
    human,model=load_inputs(config,Path('wdr36'))
    for site in (16,21,47):
        result=residue_environment(human,site)
        assert result['aa']=='G'
        assert result['neighborhood_reference']=='backbone heavy atoms (N, CA, C, O)'
        assert result['sidechain_measurements_status']=='not_applicable'
        assert result['sidechain_sasa_A2'] is None
        assert result['sidechain_coordinates'] is None
        assert result['contacts_5_A']
        assert result['hydrogen_bond_candidates']==[]
    # The model side is also supported when its corresponding residue is glycine.
    model_gly=next(i+1 for i,r in enumerate(model['residues']) if r.resname=='GLY')
    result=residue_environment(model,model_gly)
    assert result['aa']=='G' and result['sidechain_sasa_A2'] is None


def test_nonglycine_missing_sidechain_atoms_remains_an_error():
    config=load_configuration('wdr36/config.json')
    human,_=load_inputs(config,Path('wdr36'))
    residue=next(r for r in human['residues'] if r.resname=='ASN')
    for atom in ('CB','CG','OD1','ND2'):
        residue.detach_child(atom)
    with pytest.raises(ValueError,match='No heavy side-chain atoms'):
        residue_environment(human,residue.id[1])
