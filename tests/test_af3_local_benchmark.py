"""Opt-in PDHA1–PDHB integration tests using the user's ignored Server ZIP."""

from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile

from nbclient import NotebookClient
import nbformat
import numpy as np
import pandas as pd
import pytest

from src.complex_workflow import analyze_complex, export_complex


REPO = Path(__file__).resolve().parents[1]
BENCHMARK = 'inputs/AlphaFold3/fold_2026_12_10_17_22_pdha1_pdhb_v2.zip'
CONFIG = {'chain_names': {'A': 'PDHA1', 'B': 'PDHB'}, 'expected_accessions': {'A': 'P08559', 'B': 'P11177'}}


@pytest.fixture
def local_data():
    root = os.environ.get('AF3_BENCHMARK_ROOT')
    if not root:
        pytest.skip('Set AF3_BENCHMARK_ROOT to the primary checkout for private AF3 validation.')
    root = Path(root).resolve()
    path = root / BENCHMARK
    assert path.is_file(), f'Corrected local AlphaFold Server ZIP is missing: {path}'
    references = {'P08559': root / 'archive/PDHA1_R378/structures/P08559_uniprot.json',
                  'P11177': root / 'archive/PDHA1_R378_legacy/structures/interface_references/P11177_uniprot.json'}
    return path, references


def test_actual_benchmark_zip_and_directory_match_independent_confidence_reads(local_data, tmp_path):
    path, references = local_data
    archive_hash = sha256(path.read_bytes()).hexdigest()
    data = analyze_complex(path, uniprot_records=references, progress=False, **CONFIG)
    assert data.validation['archive_sha256'] == archive_hash
    assert len(data.models) == 5
    assert data.model_summary.server_rank_index.tolist() == list(range(5))
    assert data.chain_summary.canonical_verified.all()
    assert data.chain_summary.groupby('label_chain').submitted_length.first().to_dict() == {'A': 390, 'B': 359}
    assert (data.chain_summary.observed_residues == data.chain_summary.submitted_length).all()
    assert len(data.token_mapping) == 5 * 749
    for chain, position, aa in [('A', 378, 'R'), ('B', 311, 'E')]:
        rows = data.token_mapping.query('label_chain == @chain and canonical_position == @position')
        assert len(rows) == 5 and (rows.amino_acid == aa).all() and rows.observed.all()
        expected_token = (390 if chain == 'B' else 0) + position - 1
        assert (rows.token_index == expected_token).all()

    extracted = tmp_path / 'extracted'
    with ZipFile(path) as archive:
        for model in data.models:
            raw = json.loads(archive.read(model.files.full_data))
            summary = json.loads(archive.read(model.files.summary_confidences))
            assert model.confidence.summary == summary
            assert model.confidence.pae.shape == (749, 749)
            assert not np.array_equal(model.confidence.pae, model.confidence.pae.T)
            np.testing.assert_array_equal(model.confidence.pae, raw['pae'])
            np.testing.assert_array_equal(model.confidence.contact_probs, raw['contact_probs'])
            np.testing.assert_array_equal(model.confidence.atom_plddts, raw['atom_plddts'])
            assert model.confidence.token_ids == tuple(zip(raw['token_chain_ids'], raw['token_res_ids']))
            assert len(model.structure.atoms) == 5785
        # Use only member paths already checked by the importer.
        for record in data.inventory:
            name = record['path']
            target = extracted / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(name) as source, target.open('xb') as destination:
                shutil.copyfileobj(source, destination)
    directory = analyze_complex(extracted, uniprot_records=references, progress=False, **CONFIG)
    assert directory.inventory == data.inventory
    assert directory.validation['member_inventory_sha256'] == data.validation['member_inventory_sha256']
    for field in ('model_summary', 'chain_summary', 'token_mapping'):
        pd.testing.assert_frame_equal(getattr(directory, field), getattr(data, field), check_exact=True)
    for archived, unpacked in zip(data.models, directory.models, strict=True):
        assert archived.structure == unpacked.structure
        np.testing.assert_array_equal(archived.confidence.pae, unpacked.confidence.pae)
        np.testing.assert_array_equal(archived.confidence.contact_probs, unpacked.confidence.contact_probs)
        np.testing.assert_array_equal(archived.confidence.atom_plddts, unpacked.confidence.atom_plddts)
    output = export_complex(data, 'actual', tmp_path / 'runs')
    assert (output / 'terms_of_use.md').read_bytes() == data.terms
    assert export_complex(data, 'actual', tmp_path / 'runs') == output
    assert sha256(path.read_bytes()).hexdigest() == archive_hash


def test_actual_benchmark_notebook_from_fresh_kernel(local_data, tmp_path):
    path, references = local_data
    notebook = nbformat.read(REPO / 'protein_complex_analysis.ipynb', as_version=4)
    nbformat.validate(notebook)
    config = next(cell for cell in notebook.cells if cell.id == 'configuration')
    # Keep the notebook's configuration independent of any host-registered data location.
    config.source = config.source.split('# Use the primary checkout', 1)[0] + (
        f'import sys\nassert Path(sys.executable).resolve() == Path({sys.executable!r}).resolve()\n'
        f'INPUT_PATH = Path({str(path)!r})\nRUN_ID = "fresh_kernel"\n'
        f'CHAIN_NAMES = {CONFIG["chain_names"]!r}\nEXPECTED_ACCESSIONS = {CONFIG["expected_accessions"]!r}\n'
        f'UNIPROT_RECORDS = { {k: str(v) for k, v in references.items()}!r}\nSHOW_DETAILS = False\n')
    final = next(cell for cell in notebook.cells if cell.id == 'export')
    final.source = final.source.replace('export_complex(analysis, RUN_ID)',
                                         f'export_complex(analysis, RUN_ID, {str(tmp_path)!r})')
    NotebookClient(notebook, timeout=90, kernel_name='python3',
                   resources={'metadata': {'path': str(REPO)}}).execute()
    manifest = json.loads((tmp_path / 'fresh_kernel/manifest.json').read_text())
    assert (tmp_path / 'fresh_kernel/token_mapping.csv').is_file()
    assert 'terms_of_use.md' in manifest['sha256']
