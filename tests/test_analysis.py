"""Scientific safety and proper-rotation tests; cached real data only."""
import numpy as np
import pytest
import shutil
from scipy.spatial.transform import Rotation
from src.config import Config
from src.structure_utils import load_protein, sequence_map, kabsch, analyze, VariantMappingError


def test_real_canonical_variant_correspondence():
    h,w = [load_protein(a) for a in Config().accessions]
    _, table, site, stats, _ = sequence_map(h,w,Config())
    assert len(h['sequence']) == 783 and len(w['sequence']) == 738
    assert site == (641,614)
    assert h['sequence'][site[0]] == 'V' and w['sequence'][site[1]] == 'E'
    assert len(table) == stats['aligned_pairs']


def test_mismatched_variant_stops_before_structural_alignment(tmp_path,monkeypatch):
    shutil.copytree('structures',tmp_path/'structures')
    monkeypatch.chdir(tmp_path)
    cfg = Config(confirmed_correspondence=None)
    with pytest.raises(VariantMappingError, match='642 is V'):
        analyze(cfg)


def test_kabsch_recovers_known_proper_transform():
    xyz = np.random.default_rng(42).normal(size=(100,3))
    rotation = Rotation.from_euler('xyz',[32,15,64],degrees=True).as_matrix()
    fixed = xyz @ rotation + np.array([4,-12,9])
    fitted, shift = kabsch(fixed,xyz)
    assert np.allclose(xyz @ fitted+shift, fixed)
    assert np.allclose(fitted.T @ fitted,np.eye(3))
    assert np.isclose(np.linalg.det(fitted),1)


def test_kabsch_refuses_reflection_as_rotation():
    xyz = np.random.default_rng(8).normal(size=(40,3))
    mirrored = xyz * [-1,1,1]
    rotation, shift = kabsch(mirrored,xyz)
    assert np.isclose(np.linalg.det(rotation),1)
    assert not np.allclose(xyz @ rotation+shift, mirrored)


def test_confirmed_mapping_and_full_atom_rigid_fit(tmp_path,monkeypatch):
    shutil.copytree('structures',tmp_path/'structures')
    monkeypatch.chdir(tmp_path)
    a=analyze(Config())
    assert a['site']==(641,614)
    assert a['structural']['converged']
    assert a['structural']['refined_pairs'] < a['structural']['initial_pairs']
    assert a['structural']['all_pairs_rmsd'] > a['structural']['refined_rmsd']
    from Bio.PDB import PDBParser
    original=np.array([atom.coord for atom in a['proteins'][1]['structure'].get_atoms()])
    expected=original@a['rotation']+a['translation']
    saved=PDBParser(QUIET=True).get_structure('saved','output/analysis/Q965N3_aligned.pdb')
    actual=np.array([atom.coord for atom in saved.get_atoms()])
    # PDB format rounds coordinates to 0.001 A.
    assert np.allclose(actual,expected,atol=0.00051)
    assert np.allclose(np.linalg.norm(np.diff(original,axis=0),axis=1),
                       np.linalg.norm(np.diff(expected,axis=0),axis=1),atol=2e-5)


def test_changed_mapping_cannot_use_stale_confirmation(tmp_path,monkeypatch):
    shutil.copytree('structures',tmp_path/'structures')
    monkeypatch.chdir(tmp_path)
    with pytest.raises(VariantMappingError):
        analyze(Config(confirmed_correspondence=(644,'E',615,'E')))
