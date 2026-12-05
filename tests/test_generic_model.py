from pathlib import Path
import pytest
from src.yaml_config import resolve_yaml
from src.pipeline import load_inputs
from src.multisite import _local_fit, _shared_anchor, LocalFitError
from src.yaml_workflow import approve_correspondences
from src.yaml_workflow import analyze_project
import numpy as np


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


class Alignment:
    def __init__(self, model_indices):
        self.indices=np.array([list(range(len(model_indices))),model_indices])


def test_multisite_anchor_skips_unmapped_first_and_intermediate_sites():
    alignment=Alignment([0,-1,2,3])
    assert _shared_anchor(alignment,[2,3,4])==(2,2)
    assert _shared_anchor(alignment,[1,2,4])==(0,0)


def test_multisite_anchor_handles_all_unmapped_sites():
    assert _shared_anchor(Alignment([-1,-1,-1]),[1,2,3]) is None


def test_unresolved_site_cannot_be_approved(tmp_path):
    (tmp_path/'analysis').mkdir()
    (tmp_path/'decisions.json').write_text('{}')
    (tmp_path/'resolved_config.yaml').write_text('visualization: {}')
    (tmp_path/'analysis/summary.json').write_text('{"sites":[{"human_site":10,"status":"unresolved"}]}')
    with pytest.raises(ValueError,match='unresolved'):
        approve_correspondences(tmp_path,[10])


def test_section_three_freezes_partial_correspondence_without_reanalysis(tmp_path, monkeypatch):
    (tmp_path/'analysis').mkdir()
    resolved=tmp_path/'resolved_config.yaml'; resolved.write_text('visualization: {}')
    summary={'sites':[
        {'human_site':10,'human_aa':'A','model_site':None,'model_aa':None,'status':'unresolved',
         'resolution_reason':'gap','sensitivity_support':0,'sensitivity_settings':18},
        {'human_site':20,'human_aa':'G','model_site':21,'model_aa':'G','status':'resolved',
         'global_CA_distance_A':1.2,'selected_local_fit':{'variant_ca_distance_A':0.4}}]}
    (tmp_path/'analysis/summary.json').write_text(__import__('json').dumps(summary))
    monkeypatch.setattr('src.yaml_workflow.analyze',lambda root,download_missing=True: summary)
    analyze_project(tmp_path,download_missing=False)
    import yaml
    frozen=yaml.safe_load(resolved.read_text())['analyzed_site_correspondence']
    assert frozen[0]['model_residue'] is None and frozen[0]['global_CA_distance_A'] is None
    assert frozen[0]['status']=='unresolved' and frozen[0]['resolution_reason']=='gap'
    assert frozen[1]['global_CA_distance_A']==1.2


def _synthetic_proteins(n=12,corrupt=0,split_domain=False):
    fixed=[];mobile=[]
    rotation=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    translation=np.array([12.,-4.,3.])
    for i in range(n):
        base=np.array([float(i)*3.,(i%2)*1.2,0.])
        fixed.append(base)
        if split_domain and i>=n//2:
            second=np.array([[0.,0.,1.],[0.,1.,0.],[-1.,0.,0.]])
            mobile.append((base-translation)@second)
        else: mobile.append((base-translation)@rotation)
    for i in range(corrupt): mobile[i+4]=mobile[i+4]+np.array([100.,0.,0.])
    def pack(points):
        residues=[]
        for p in points:
            residues.append({a:type('Atom',(),{'coord':p+off})() for a,off in [('N',np.array([0.,.1,0.])),('CA',np.zeros(3)),('C',np.array([0.,-.1,0.]))]})
        return {'ca':np.array(points),'plddt':np.full(n,95.),'residues':residues}
    return pack(fixed),pack(mobile)


def _local_settings():
    return dict(local_atoms=['N','CA','C'],local_guard=2,min_plddt=70.,outlier_distance=3.,max_iterations=20,
                local_min_residues=6,local_min_atoms=18,local_min_flank_residues=2,local_min_retention=.5)


def test_local_fit_requires_independent_multi_residue_coverage():
    proteins=_synthetic_proteins();pairs=np.array([[i,i] for i in range(12)])
    result=_local_fit(proteins,pairs,(6,6),_local_settings(),10)
    assert result['fit']['retained_residues']>=6 and result['fit']['retained_atoms']>=18
    with pytest.raises(LocalFitError,match='Insufficient'):
        _local_fit(proteins,pairs[:1],(0,0),_local_settings(),1)


def test_local_fit_handles_independently_rotated_domains():
    proteins=_synthetic_proteins(n=24,split_domain=True);pairs=np.array([[i,i] for i in range(24)])
    result=_local_fit(proteins,pairs[np.abs(pairs[:,0]-4)<=6],(4,4),_local_settings(),6)
    assert result['fit']['retained_residues']>=6
    assert result['fit']['held_out_target_CA_distance_A']<1e-3


def test_local_fit_rejects_degenerate_single_residue_fit():
    proteins=_synthetic_proteins();settings=_local_settings();settings['local_guard']=0
    with pytest.raises(LocalFitError,match='Insufficient'):
        _local_fit(proteins,np.array([[0,0]]),(6,6),settings,1)


def test_local_fit_rejects_excessive_local_outliers():
    proteins=_synthetic_proteins(corrupt=8);pairs=np.array([[i,i] for i in range(12)])
    with pytest.raises(LocalFitError,match='coverage|retention'):
        _local_fit(proteins,pairs,(6,6),_local_settings(),10)
