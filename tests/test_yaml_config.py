"""Strict YAML parsing and multisite selection without touching completed runs."""
from pathlib import Path
import pytest

from src.yaml_config import resolve_yaml, prepare_yaml_run
from src.multisite_visualization import select_sites, movie_duration
from src.workflow import _verify_mature_mapping
from src.variant_interpretation import describe_substitution


def _write(tmp_path,body):
    path=tmp_path/'project.yaml';path.write_text(body,encoding='utf-8');return path


BASE='''human: {{gene: WDR36, uniprot: Q8NI36}}
worm: {{gene: Y45F10D.7, uniprot: O62477}}
variants: [{variants}]
numbering: precursor
project: {{output_directory: '{output}'}}
'''


@pytest.mark.parametrize('variants,sites,mode',[
    ('N299S',1,'single'),('N299S, N299C',1,'single'),
    ('N299S, A300V',2,'sequential'),('N299del, A300del',2,'sequential'),
    ('N299S, A300del',2,'sequential'),('N299S, N299del',1,'single'),
    ('N299S, N299del, A300del',2,'sequential')])
def test_variant_grouping_and_defaults(tmp_path,variants,sites,mode):
    path=_write(tmp_path,BASE.format(variants=variants,output=tmp_path/'run'))
    root,config,summary,_,_=resolve_yaml(path)
    assert len(config['variants'])==sites
    assert config['visualization']['mode']==mode
    assert len(summary['variants'])==len(variants.split(', '))
    assert config['run_id'].startswith('WDR36_')
    assert root==tmp_path/'run'


def test_unknown_missing_duplicate_and_invalid(tmp_path):
    for extra,match in [('sequnce: {}','Did you mean sequence'),('variants: [N299Q]','Duplicate YAML key')]:
        path=_write(tmp_path,BASE.format(variants='N299S',output=tmp_path/'run')+extra+'\n')
        with pytest.raises(ValueError,match=match):resolve_yaml(path)
    for variant in ('N0S','N299N','N299*','N299delinsS'):
        path=_write(tmp_path,BASE.format(variants=variant,output=tmp_path/'run'))
        with pytest.raises(ValueError):resolve_yaml(path)
    path=_write(tmp_path,'worm: {gene: Y45F10D.7, uniprot: O62477}\nvariants: [N299S]\nnumbering: precursor\n')
    with pytest.raises(ValueError,match='Missing required human'):resolve_yaml(path)


def test_mature_requires_verified_reference_and_conflicts(tmp_path):
    text=BASE.format(variants='N299S',output=tmp_path/'run').replace('numbering: precursor','numbering: mature')
    path=_write(tmp_path,text)
    with pytest.raises(ValueError,match='precursor_residue and reference_sequence'):resolve_yaml(path)
    path=_write(tmp_path,BASE.format(variants='N299S',output=tmp_path/'run')+'sites: {N299: {precursor_residue: 355}}\n')
    with pytest.raises(ValueError,match='conflicts'):resolve_yaml(path)
    mature=tmp_path/'mature.fasta';mature.write_text('>mature\nACDE\n',encoding='utf-8')
    _verify_mature_mapping(dict(reference_sequence=str(mature),reported_residue=1,human_residue=2,
        expected_human_aa='A'),'MACDE')
    with pytest.raises(ValueError,match='not configured'):
        _verify_mature_mapping(dict(reference_sequence=str(mature),reported_residue=1,human_residue=3,
            expected_human_aa='A'),'MACDE')


def test_resume_uses_frozen_defaults_and_protects_existing_run(tmp_path):
    path=_write(tmp_path,BASE.format(variants='N299S',output=tmp_path/'run'))
    root,config,_=prepare_yaml_run(path)
    assert (root/'project.yaml').read_text()==path.read_text()
    assert (root/'resolved_config.yaml').is_file()
    root2,config2,_=prepare_yaml_run(path)
    assert root2==root and config2==config
    path.write_text(path.read_text().replace('N299S','N299C'))
    with pytest.raises(FileExistsError,match='different project YAML'):prepare_yaml_run(path)


@pytest.mark.parametrize('name,site,model_site,alternates',[
    ('PNPT1',642,615,0),('WDR36',299,296,1),('PDHA1',378,372,2)])
def test_validated_project_yaml_examples(name,site,model_site,alternates):
    root=Path(__file__).resolve().parents[1]
    _,config,summary,_,_=resolve_yaml(root/'configs'/f'{name}.yaml')
    assert len(config['variants'])==1
    descriptor=config['variants'][0]
    assert descriptor['human_residue']==site
    assert descriptor['model_candidate_residue']==model_site
    assert len(descriptor['substitutions'])==alternates
    assert summary['grouped_sites'][0]['precursor_residue']==site


def test_substitution_interpretation_is_site_independent_and_restrained():
    cysteine=describe_substitution('R','C')
    histidine=describe_substitution('R','H')
    assert cysteine['reference_charge']=='positive' and cysteine['alternate_charge']=='neutral'
    assert histidine['alternate_charge']=='protonation dependent'
    assert 'protonation state' in histidine['interpretation']
    assert 'hypothesis' in cysteine['interpretation']


def test_missense_and_deletion_at_one_site_remain_independent(tmp_path):
    path=_write(tmp_path,BASE.format(variants='N299S, N299del',output=tmp_path/'run'))
    _,config,_,_,_=resolve_yaml(path)
    site=config['variants'][0]
    assert site['type']=='mixed'
    assert site['deletion_notations']==['N299del']
    assert [row['human_alt'] for row in site['substitutions']]==['S']
    assert site['independent_variants'] is True


def test_detailed_movie_remains_available_for_one_site(tmp_path):
    path=_write(tmp_path,BASE.format(variants='N299S',output=tmp_path/'run')+
        'animation: {movie_type: detailed}\n')
    assert resolve_yaml(path)[1]['animation']['movie_type']=='detailed'
    path=_write(tmp_path,BASE.format(variants='N299S, A300V',output=tmp_path/'run')+
        'animation: {movie_type: detailed}\n')
    with pytest.raises(ValueError,match='single selected site'):resolve_yaml(path)
