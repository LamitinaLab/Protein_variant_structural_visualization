from pathlib import Path
import pytest
from src.yaml_config import resolve_yaml
from src.pipeline import load_inputs


def write_yaml(tmp_path, text):
    p=tmp_path/'project.yaml'; p.write_text(text,encoding='utf-8'); return p


def test_arbitrary_model_species_and_display_name(tmp_path):
    p=write_yaml(tmp_path, '''
human: {gene: TESTH, uniprot: P00001}
model: {species: Danio rerio, gene: testm, uniprot: Q00001, display_name: Zebrafish}
variants: [A10V, G20del]
numbering: precursor
sites:
  A10:
    model_residue: 11
    model_reference: A
    model_variants: [A11V]
''')
    _, cfg, summary, _, _=resolve_yaml(p)
    assert cfg['model']['species']=='Danio rerio'
    assert cfg['model']['label_prefix']=='Zebrafish'
    assert summary['model']['gene']=='testm'
    assert [s['human_residue'] for s in cfg['variants']]==[10,20]
    assert cfg['variants'][0]['model_candidate_residue']==11


def test_legacy_worm_schema_normalizes_to_model(tmp_path):
    p=write_yaml(tmp_path, '''
human: {gene: TESTH, uniprot: P00001}
worm: {gene: model-1, uniprot: Q00001}
variants: [A10V]
numbering: precursor
''')
    _, cfg, _, _, _=resolve_yaml(p)
    assert cfg['model']['gene']=='model-1'
    assert cfg['model']['species']=='Caenorhabditis elegans'


def test_conflicting_model_and_worm_rejected(tmp_path):
    p=write_yaml(tmp_path, '''
human: {gene: TESTH, uniprot: P00001}
model: {species: Danio rerio, gene: testm, uniprot: Q00001}
worm: {gene: pdha-1, uniprot: P52899}
variants: [A10V]
numbering: precursor
''')
    with pytest.raises(ValueError,match='Conflicting model and legacy worm'):
        resolve_yaml(p)


def test_model_species_mismatch_is_rejected(tmp_path, monkeypatch):
    config={'human': {'accession':'P1','species':'Homo sapiens','gene':'H'},
            'model': {'accession':'Q1','species':'Danio rerio','gene':'M'}}
    fake={'metadata': {'organism': {'scientificName':'Mus musculus'}, 'genes': []}}
    monkeypatch.setattr('src.pipeline.load_protein', lambda *args, **kwargs: fake)
    with pytest.raises(ValueError,match='species mismatch'):
        load_inputs(config,tmp_path,fetch=False)
