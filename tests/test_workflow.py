"""Safety and configuration checks for the notebook-facing workflow."""
from copy import deepcopy
from pathlib import Path

import pytest

from src.workflow import _experimental_structures, build_configuration, prepare_project
from src.pipeline import fixed_simplified_scene_data


def example(root):
    return dict(run_directory=str(root),run_id='NEW_PROTEIN_001',run_name='New protein example',
        human=dict(name='Human reference',gene='PNPT1',accession='Q8TCS8',species='Homo sapiens'),
        model=dict(name='Worm ortholog',gene='pnpt-1',accession='Q965N3',species='Caenorhabditis elegans'),
        target=dict(residue=642,numbering='precursor',reference_aa='V',alternates=['A','G'],
            model_residue_override=None,expected_model_aa='E'),
        experimental_pdbs=[],interface_analysis=False,
        rendering=dict(movie_type='simplified',resolution=[1920,1080],fps=30))


def test_single_input_block_keeps_two_alternates_at_one_site(tmp_path):
    config=build_configuration(example(tmp_path/'new_run'))
    assert config['variant']['human_residue']==642
    assert [row['human_alt'] for row in config['variant']['substitutions']]==['A','G']
    assert config['variant']['model_candidate_residue'] is None


def test_reported_numbering_requires_verified_precursor_position(tmp_path):
    project=example(tmp_path/'new_run')
    project['target'].update(residue=349,numbering='mature')
    with pytest.raises(ValueError,match='precursor_residue'):
        build_configuration(project)
    project['target']['precursor_residue']=378
    assert build_configuration(project)['variant']['human_residue']==378


def test_new_run_never_replaces_existing_payload_and_resume_is_non_destructive(tmp_path):
    project=example(tmp_path/'new_run')
    root,config=prepare_project(project)
    sentinel=root/'analysis'/'keep.txt';sentinel.write_text('keep')
    resumed,loaded=prepare_project(project)
    assert resumed==root and loaded['run_id']==config['run_id'] and sentinel.read_text()=='keep'
    changed=deepcopy(project);changed['human']['accession']='DIFFERENT'
    with pytest.raises(FileExistsError,match='another run'):
        prepare_project(changed)
    assert sentinel.read_text()=='keep'
    occupied=tmp_path/'occupied';occupied.mkdir();(occupied/'result.txt').write_text('keep')
    with pytest.raises(FileExistsError):prepare_project({**project,'run_directory':str(occupied)})
    assert (occupied/'result.txt').read_text()=='keep'


def test_simplified_movie_uses_selected_saved_fit_without_altering_analysis():
    global_fit={'matrix':'GLOBAL'};local_fit={'matrix':'LOCAL'}
    original={'fits':{'global':global_fit,'local':local_fit}}
    chosen=fixed_simplified_scene_data(original,'global')
    assert chosen['fits']['global'] is global_fit and chosen['fits']['local'] is global_fit
    assert original['fits']['local'] is local_fit
    assert chosen['alignment_caption']=='Global structural superposition'
    with pytest.raises(ValueError,match='available simplified alignment'):
        fixed_simplified_scene_data(original,'domain')


def test_optional_experimental_pdb_is_cached_and_parsed_without_interface_analysis(tmp_path):
    root,_=prepare_project(example(tmp_path/'new_run'))
    source=Path('structures/Q8TCS8.pdb').resolve()
    records=_experimental_structures(root,[str(source)],download_missing=False)
    assert records[0]['models']>=1 and records[0]['chains']>=1
    assert (root/'analysis/experimental_pdb_inputs.json').is_file()
