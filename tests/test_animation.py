import numpy as np
import pytest
from src.config import Config
from src.animation import timeline,render_movie


def test_phase_continuity_and_exact_convergence():
    cfg=Config()
    for t in (7,12,17,23,24):
        left,right=timeline(t-1e-7,cfg),timeline(t+1e-7,cfg)
        for key in left:
            assert abs(left[key]-right[key])<1e-4
    assert timeline(0,cfg)['spread']==1
    assert timeline(12,cfg)['spread']==0
    assert timeline(25,cfg)['zoom']==1
    assert timeline(24,cfg)==timeline(25,cfg)


def test_actor_matrices_preserve_alignment_after_convergence():
    from src.rendering import MolecularScene
    from scipy.spatial.transform import Rotation
    scene=object.__new__(MolecularScene)
    scene.center=np.array([10.,15.,-8.])
    rng=np.random.default_rng(7)
    aligned=rng.normal(size=(20,3))
    q=Rotation.from_euler('y',144,degrees=True).as_matrix()
    matrix=scene.transform(q,np.zeros(3))
    moved=(np.c_[aligned,np.ones(len(aligned))]@matrix.T)[:,:3]
    assert np.allclose(np.linalg.norm(np.diff(moved,axis=0),axis=1),
                       np.linalg.norm(np.diff(aligned,axis=0),axis=1))
    assert np.isclose(np.linalg.det(matrix[:3,:3]),1)


def test_movie_approval_guards():
    for preview in (True,False):
        with pytest.raises(PermissionError):
            render_movie(None,None,Config(),preview=preview)
