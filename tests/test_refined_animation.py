"""Scientific and rendering checks for the approved rigid global-to-local story."""
import numpy as np
import pytest
from src.final_validation import validate_science,verify_results_preserved
from src.refined_animation import RigidTimeline,PresentationConfig,reusable_geometry,PresentationScene,render_presentation_movie


@pytest.fixture(scope='module')
def validated():return validate_science()


def test_final_science_recomputed_from_atoms(validated):
    v=validated['validation']
    assert v['targets_and_plus_minus_2_excluded']
    assert v['local_fit_atoms']==45 and v['local_fit_residues']==15
    assert v['local_backbone_rmsd_A']==pytest.approx(.4079280681,abs=1e-9)
    assert v['heldout_CA_separation_A']==pytest.approx(.2721788099,abs=1e-9)
    assert v['sequence_support_settings']==v['tested_settings']==18
    assert all(row['below_70_count']==0 for row in v['confidence'])


def test_interpolation_preserves_geometry_and_keeps_reference_fixed(validated):
    timeline=RigidTimeline(validated)
    worm=validated['proteins'][1]['ca'][::10]
    lengths=np.linalg.norm(np.diff(worm,axis=0),axis=1)
    reference=validated['proteins'][0]['ca'][641].copy();distances=[]
    for t in np.linspace(17,22,101):
        state=timeline.state(t);m=state['alignment']
        moved=(np.c_[worm,np.ones(len(worm))]@m.T)[:,:3]
        assert np.allclose(np.linalg.norm(np.diff(moved,axis=0),axis=1),lengths,atol=1e-10)
        assert np.allclose(m[:3,:3].T@m[:3,:3],np.eye(3),atol=1e-10)
        assert np.isclose(np.linalg.det(m[:3,:3]),1)
        ca=timeline.ca_points(state);assert np.array_equal(ca[0],reference)
        distances.append(np.linalg.norm(ca[0]-ca[1]))
    assert np.all(np.diff(distances)<=0)
    assert distances[0]==pytest.approx(5.4449103269,abs=1e-8)
    assert distances[-1]==pytest.approx(.2721788099,abs=1e-8)


def test_phase_boundaries_and_three_second_hold(validated):
    timeline=RigidTimeline(validated)
    for t in (7,12,17,22,26,27):
        a,b=timeline.state(t-1e-7),timeline.state(t+1e-7)
        assert np.allclose(a['alignment'],b['alignment'],atol=1e-5)
        for key in ('spread','highlight','camera_focus','zoom_global','zoom_local','context_fade','angle','view_adjustment'):
            assert abs(a[key]-b[key])<1e-4
    assert np.array_equal(timeline.state(17)['alignment'],timeline.global_matrix)
    assert np.array_equal(timeline.state(22)['alignment'],timeline.local_matrix)
    for t in (27,28,29,30):
        state=timeline.state(t)
        assert state['angle']==timeline.state(27)['angle']
        assert state['context_fade']==1 and state['phase']==6


def test_rendered_hold_and_hidden_distant_geometry(validated):
    cfg=PresentationConfig();geometry=reusable_geometry(validated,cfg)
    originals=[m.points.copy() for m in geometry['cartoons']]
    scene=PresentationScene(validated,geometry,cfg,resolution=(960,540))
    try:
        first=scene.frame(27);last=scene.frame(30)
        assert np.array_equal(first,last)
        state=scene.timeline.state(30);mid=scene.timeline.ca_points(state).mean(0)
        for i,mesh in enumerate(scene.meshes):
            a=np.eye(4) if i==0 else state['alignment']
            xyz=mesh.points@a[:3,:3].T+a[:3,3]
            distant=np.linalg.norm(xyz-mid,axis=1)>=cfg.hidden_radius
            assert (mesh['rgba'][distant,3]==0).all()
            assert np.array_equal(geometry['cartoons'][i].points,originals[i])
    finally:scene.close()
    assert verify_results_preserved()>0


def test_full_resolution_export_still_requires_approval():
    with pytest.raises(PermissionError):render_presentation_movie(None,None,PresentationConfig(),preview=False)
