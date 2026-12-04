from pathlib import Path
import json
import pytest
from src.archive_utils import (initialize_run,plan_archive,create_archive,validate_archive,
    browse_archives,restore_archive,digest,readiness)
from src.run_config import configuration_template,save_configuration
from src.pipeline import save_summary,register_outputs


def fixture_run(path):
    c=configuration_template();c.update(run_id='fixture_1',run_name='Synthetic archive fixture')
    c['human'].update(gene='REFERENCE',accession='TEST1',name='Reference')
    c['model'].update(gene='MODEL',accession='TEST2',name='Model',species='Test organism')
    c['variant'].update(human_residue=10,expected_human_aa='V')
    initialize_run(path,'fixture_1',c)
    save_summary(path,dict(run_id='fixture_1',interpretation='Synthetic test fixture',mapped_model_residue=9,mapped_model_aa='E',
        sequence={'identity_percent':50},structural={},plddt={}))
    (path/'analysis/transforms').mkdir();(path/'analysis/transforms/global.json').write_text('{}')
    (path/'analysis/sequence_alignment.txt').write_text('Synthetic alignment fixture')
    return path


def test_copy_archive_dry_run_integrity_restore_filter_and_tamper_detection(tmp_path):
    run=fixture_run(tmp_path/'run');before={p.relative_to(run).as_posix():digest(p) for p in run.rglob('*') if p.is_file()}
    plan=plan_archive(run,tmp_path/'archives','fixture',include_source=False,include_notebook=False)
    assert not plan['ambiguous'];assert not (tmp_path/'archives').exists()
    archive=create_archive(plan,archive_id='fixture_1')
    assert validate_archive(archive,verify_imports=False,decode_movies=False)['valid']
    assert before=={p.relative_to(run).as_posix():digest(p) for p in run.rglob('*') if p.is_file()}
    assert len(browse_archives(tmp_path/'archives',human_gene='REFERENCE',model_organism='Test'))==1
    with pytest.raises(FileExistsError):create_archive(plan)
    restored=restore_archive(archive,tmp_path/'followup','fixture_2')
    assert json.loads((restored/'config.json').read_text())['run_id']=='fixture_2'
    assert json.loads((restored/'archived_config.json').read_text())['run_id']=='fixture_1'
    assert validate_archive(archive,verify_imports=False,decode_movies=False)['valid']
    (archive/'analysis/sequence_alignment.txt').write_text('tampered')
    with pytest.raises(ValueError,match='Checksum'):validate_archive(archive,False,False)


def test_ambiguous_file_and_nonempty_initialization_are_blocked(tmp_path):
    run=fixture_run(tmp_path/'run');(run/'unknown.bin').write_bytes(b'unknown evidence')
    plan=plan_archive(run,tmp_path/'archive','fixture',include_source=False)
    assert len(plan['ambiguous'])==1
    with pytest.raises(ValueError,match='ambiguous'):create_archive(plan)
    with pytest.raises(FileExistsError,match='contains results'):initialize_run(run,'other')


def test_required_file_cannot_escape_run(tmp_path):
    run=fixture_run(tmp_path/'run');c=json.loads((run/'config.json').read_text());c['required_files']=['../outside.txt'];save_configuration(run/'config.json',c)
    with pytest.raises(ValueError,match='escapes'):plan_archive(run,tmp_path/'archive','fixture',include_source=False)


def test_optional_asset_exclusions_are_explicit_and_leave_active_config_unchanged(tmp_path):
    run=fixture_run(tmp_path/'run');cfg=json.loads((run/'config.json').read_text())
    cfg['approved_movies']=['movies/final.mp4'];cfg['required_files']=['structures/input.pdb']
    (run/'movies/final.mp4').write_bytes(b'not a real movie; explicitly excluded')
    (run/'structures/input.pdb').write_text('synthetic input')
    save_configuration(run/'config.json',cfg);before=digest(run/'config.json')
    plan=plan_archive(run,tmp_path/'archive','fixture',include_source=False,include_notebook=False,
                      include_movies=False,include_structures=False)
    archive=create_archive(plan)
    manifest=json.loads((archive/'manifest.json').read_text())
    assert set(manifest['omitted_files'])=={'movies/final.mp4','structures/input.pdb'}
    assert digest(run/'config.json')==before
    assert validate_archive(archive,False,False)['valid']


def test_readiness_uses_saved_multisite_transform_for_legacy_json_run(tmp_path):
    run=fixture_run(tmp_path/'run')
    (run/'analysis/summary.json').write_text(json.dumps({'shared':{},'sites':[{'human_site':10}]}))
    (run/'analysis/global_transform.json').write_text(json.dumps({'matrix':[],'fit':{}}))
    (run/'analysis/transforms/global.json').unlink()
    state=readiness(run)
    assert state['ready']
    assert 'analysis/global_transform.json' in state['required']
    assert 'analysis/transforms/global.json' not in state['required']


def test_final_movie_registration_includes_validation_sidecar_in_archive_plan(tmp_path):
    run=fixture_run(tmp_path/'run')
    movie=run/'movies/final.mp4';sidecar=movie.with_suffix('.validation.json')
    movie.write_bytes(b'fixture movie');sidecar.write_text('{"codec":"h264"}')
    config=json.loads((run/'config.json').read_text())
    register_outputs(config,run,[movie],'approved_movies')
    saved=json.loads((run/'config.json').read_text())
    assert 'movies/final.mp4' in saved['approved_movies']
    assert 'movies/final.validation.json' in saved['required_files']
    plan=plan_archive(run,tmp_path/'archives','fixture',include_source=False,include_notebook=False)
    included={row['destination']:row['role'] for row in plan['files'] if row['decision']=='copy'}
    assert plan['readiness']['ready'] and not plan['ambiguous']
    assert included['movies/final.mp4']=='approved_movie'
    assert included['movies/final.validation.json']=='scientific_analysis'
