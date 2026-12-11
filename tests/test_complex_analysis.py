"""Synthetic Server-format fixtures for complex input and confidence validation."""

import json
from pathlib import Path
from stat import S_IFLNK
from zipfile import ZipFile, ZipInfo

import numpy as np
import pytest

from src.complex_workflow import analyze_complex, export_complex


PREFIX = 'fold_synthetic'


def _loop(category, fields, entries):
    return '\n'.join(['loop_', *[f'{category}.{key}' for key in fields.split()],
                      *[' '.join(map(str, row)) for row in entries], '#', ''])


def _structure(*, identical=False, ambiguous=False, missing=False):
    auth = (30, 10) if ambiguous else (101, 101)
    insertions = ('?', '?') if ambiguous else ('?', 'A')
    entries = [('A', '1', 10, 'ALA', 'AX', auth[0], insertions[0]),
               ('A', '1', 30, 'GLY', 'AX', auth[1], insertions[1]),
               ('B', '1' if identical else '2', 10 if identical else 4, 'ALA' if identical else 'GLU', 'BX', 501, '?')]
    if identical:
        entries.append(('B', '1', 30, 'GLY', 'BX', 504, '?'))
    entities = [('1', 'polypeptide(L)')] + ([] if identical else [('2', 'polypeptide(L)')])
    polys = [(e, n, mon) for _, e, n, mon, *_ in entries[:2 if identical else 3]]
    atoms = [('ATOM', index, 'C', 'CA', chain, entity, num, mon, auth_chain, auth_number, insertion,
              index, 0, 0, 80 + index)
             for index, (chain, entity, num, mon, auth_chain, auth_number, insertion) in enumerate(entries, 1)
             if not (missing and index == 2)]
    return ('data_complex\n' + _loop('_struct_asym', 'id entity_id', [('A', '1'), ('B', '1' if identical else '2')])
            + _loop('_entity_poly', 'entity_id type', entities) + _loop('_entity_poly_seq', 'entity_id num mon_id', polys)
            + _loop('_pdbx_poly_seq_scheme', 'asym_id entity_id seq_id mon_id pdb_strand_id auth_seq_num pdb_ins_code', entries)
            + _loop('_atom_site', 'group_PDB id type_symbol label_atom_id label_asym_id label_entity_id label_seq_id '
                    'label_comp_id auth_asym_id auth_seq_id pdbx_PDB_ins_code Cartn_x Cartn_y Cartn_z B_iso_or_equiv', atoms))


def _job(identical=False):
    chains = [dict(proteinChain={'sequence': 'AG', 'count': 2 if identical else 1})]
    if not identical:
        chains.append(dict(proteinChain={'sequence': 'E', 'count': 1}))
    return [dict(name='synthetic', sequences=chains, modelSeeds=['2'], version=3, dialect='alphafoldserver')]


def _full(*, identical=False, missing=False):
    if identical:
        return dict(atom_chain_ids=['A', 'A', 'B', 'B'], atom_plddts=[81, 82, 83, 84],
                    token_chain_ids=['A', 'A', 'B', 'B'], token_res_ids=[10, 30, 10, 30], pae=np.ones((4, 4)).tolist())
    return dict(atom_chain_ids=['A', 'B'] if missing else ['A', 'A', 'B'],
                atom_plddts=[81.04, 83] if missing else [81.04, 82, 83],
                token_chain_ids=['B', 'A', 'A'],
                token_res_ids=[4, 10, 30], pae=[[0.5, 5, 7], [2, 0.5, 1], [3, 1, 0.5]])


def _bundle(path: Path, *, identical=False, ambiguous=False, missing=False):
    path.mkdir()
    cif = _structure(identical=identical, ambiguous=ambiguous, missing=missing)
    if ambiguous:
        # Same chain IDs are compatible with both distinct numbering schemes.
        cif = cif.replace('AX', 'A').replace('BX', 'B').replace('501', '4')
    (path / f'{PREFIX}_model_0.cif').write_text(cif)
    (path / f'{PREFIX}_job_request.json').write_text(json.dumps(_job(identical)))
    (path / f'{PREFIX}_full_data_0.json').write_text(json.dumps(_full(identical=identical, missing=missing)))
    summary = {'ptm': 0.8, 'chain_ids': ['A', 'B']}
    if not identical:
        summary['chain_pair_pae_min'] = [[0.5, 2], [5, 0.5]]
    (path / f'{PREFIX}_summary_confidences_0.json').write_text(json.dumps(summary))
    return path


def _replace_json(path, suffix, **values):
    f = path / f'{PREFIX}_{suffix}.json'
    f.write_text(json.dumps(json.loads(f.read_text()) | values))


def test_token_order_noncontiguous_labels_and_insertion_codes(tmp_path):
    data = analyze_complex(_bundle(tmp_path / 'data'), progress=False)
    tokens = data.token_mapping
    assert list(tokens.label_seq_id) == [4, 10, 30]
    assert list(tokens.label_chain) == ['B', 'A', 'A']
    assert list(tokens.auth_seq_id) == ['501', '101', '101']
    assert tokens.insertion_code.iloc[:2].isna().all()
    assert tokens.insertion_code.iloc[2] == 'A'
    assert list(tokens.sequence_position) == [1, 1, 2]
    assert tokens.canonical_position.isna().all()
    confidence = data.models[0].confidence
    assert confidence.pae[0, 1] == 5 and confidence.pae[1, 0] == 2
    assert confidence.contact_probs is None and 'summary.iptm' in confidence.missing_optional
    assert confidence.atom_plddts[0] == 81.04 and data.models[0].structure.atoms[0].cif_plddt == 81
    assert data.model_summary.iloc[0]['chain_pair_pae_min[B->A]_A'] == 5


def test_identical_subunits_keep_distinct_chain_instances(tmp_path):
    data = analyze_complex(_bundle(tmp_path / 'data', identical=True), progress=False)
    assert data.models[0].structure.chains == {'A': 'AG', 'B': 'AG'}
    tokens = data.token_mapping
    assert len(tokens[['label_chain', 'label_seq_id']].drop_duplicates()) == 4
    assert tokens.entity_id.nunique() == 1


def test_missing_observations_are_reported_without_dropping_tokens(tmp_path):
    data = analyze_complex(_bundle(tmp_path / 'data', missing=True), progress=False)
    assert list(data.token_mapping.observed) == [True, True, False]
    assert data.chain_summary.iloc[0].missing_label_seq_ids == '[30]'


def test_ambiguous_label_and_author_token_mapping_fails(tmp_path):
    with pytest.raises(ValueError, match='Ambiguous token mapping'):
        analyze_complex(_bundle(tmp_path / 'data', ambiguous=True), progress=False)


@pytest.mark.parametrize(('change', 'error'), [
    ('missing', 'Missing files'), ('malformed', 'invalid JSON'), ('dimensions', 'shape'),
    ('full_swap', 'Mismatched mmCIF/full data'), ('summary_swap', 'Mismatched summary/full data'),
    ('basename', 'Mismatched model association'), ('duplicate', 'Duplicate.*association'),
    ('tokens', 'Duplicate or ambiguous confidence token'), ('range', 'out-of-range'),
])
def test_reject_incorrect_or_malformed_confidence(tmp_path, change, error):
    path = _bundle(tmp_path / 'data')
    full = path / f'{PREFIX}_full_data_0.json'
    if change == 'missing':
        full.unlink()
    elif change == 'malformed':
        full.write_text('{invalid')
    elif change == 'dimensions':
        _replace_json(path, 'full_data_0', pae=[[1, 2], [2, 1]])
    elif change == 'full_swap':
        _replace_json(path, 'full_data_0', atom_plddts=[91, 92, 93])
    elif change == 'summary_swap':
        _replace_json(path, 'summary_confidences_0', chain_pair_pae_min=[[0.5, 9], [9, 0.5]])
    elif change == 'basename':
        full.rename(path / 'fold_unrelated_full_data_0.json')
    elif change == 'duplicate':
        (path / 'nested').mkdir()
        (path / 'nested' / full.name).write_bytes(full.read_bytes())
    elif change == 'tokens':
        _replace_json(path, 'full_data_0', token_res_ids=[4, 10, 10])
    else:
        _replace_json(path, 'full_data_0', atom_plddts=[80, 101, 83])
    with pytest.raises(ValueError, match=error):
        analyze_complex(path, progress=False)


@pytest.mark.parametrize('member', ['../elsewhere.json', '/absolute', 'a/../../elsewhere', 'X:alt', 'a\\escape',
                                   'sample/CON.txt', 'root/trailing.'])
def test_reject_unsafe_zip_paths(tmp_path, member):
    path = tmp_path / 'bad.zip'
    with ZipFile(path, 'w') as archive:
        entry = ZipInfo('placeholder')
        # ZipInfo's constructor normalizes Windows backslashes before writing.
        entry.filename = member
        archive.writestr(entry, b'unsafe name')
    with pytest.raises(ValueError, match='Unsafe result path'):
        analyze_complex(path, progress=False)


def test_reject_zip_symlink(tmp_path):
    path = tmp_path / 'bad.zip'
    member = ZipInfo('link')
    member.create_system = 3
    member.external_attr = (S_IFLNK | 0o777) << 16
    with ZipFile(path, 'w') as archive:
        archive.writestr(member, b'destination')
    with pytest.raises(ValueError, match='Unsupported ZIP entry'):
        analyze_complex(path, progress=False)


def test_canonical_identity_and_run_collisions(tmp_path):
    path = _bundle(tmp_path / 'data')
    ref = tmp_path / 'reference.json'
    ref.write_text(json.dumps({'primaryAccession': 'TEST1', 'sequence': {'value': 'GA'}}))
    with pytest.raises(ValueError, match='Incorrect expected protein identity'):
        analyze_complex(path, expected_accessions={'A': 'TEST1'}, uniprot_records={'TEST1': ref}, progress=False)
    ref.write_text(json.dumps({'primaryAccession': 'TEST1', 'sequence': {'value': 'AG'}}))
    data = analyze_complex(path, expected_accessions={'A': 'TEST1'}, uniprot_records={'TEST1': ref}, progress=False)
    assert list(data.token_mapping.canonical_position.dropna()) == [1, 2]
    run = export_complex(data, 'test_run', tmp_path / 'runs')
    assert export_complex(data, 'test_run', tmp_path / 'runs') == run
    different = analyze_complex(path, chain_names={'A': 'another name'}, progress=False)
    with pytest.raises(FileExistsError, match='different provenance'):
        export_complex(different, 'test_run', tmp_path / 'runs')
    (run / 'token_mapping.csv').write_text('tampered')
    with pytest.raises(ValueError, match='checksum'):
        export_complex(data, 'test_run', tmp_path / 'runs')
