import numpy as np
import pytest
from src.simple_presentation import (SimpleConfig,SimpleTimeline,SimpleScene,
    load_local_scene_data,reusable_geometry,render_simple)


def test_single_saved_local_transform_at_every_time():
    cfg=SimpleConfig();data=load_local_scene_data();timeline=SimpleTimeline(data,cfg)
    matrix=data['fits']['local']['matrix']
    reference=data['proteins'][0]['ca'][641]
    for t in np.linspace(0,22,89):
        state=timeline.state(t)
        assert np.array_equal(state['alignment'],matrix)
        ca=timeline.ca_points(state)
        assert np.array_equal(ca[0],reference)
        assert np.linalg.norm(ca[0]-ca[1])==pytest.approx(.2721788099,abs=1e-9)
    assert timeline.state(0)['spread']==1
    assert timeline.state(9)['spread']==0


def test_continuity_and_five_second_hold():
    cfg=SimpleConfig();timeline=SimpleTimeline(load_local_scene_data(),cfg)
    for t in (5,9,13,14,16,17):
        a,b=timeline.state(t-1e-7),timeline.state(t+1e-7)
        for key in ('angle','spread','highlight','camera_focus','zoom_global','context_fade','view_adjustment'):
            assert abs(a[key]-b[key])<1e-4
    for t in (17,18,20,22):
        state=timeline.state(t)
        assert state['phase']==5
        assert state['angle']==timeline.state(17)['angle']
        assert state['context_fade']==1
    assert cfg.duration==22


def test_simple_render_hold_and_native_meshes_unchanged():
    data=load_local_scene_data();cfg=SimpleConfig();geometry=reusable_geometry(data,cfg)
    original=[m.points.copy() for m in geometry['cartoons']]
    scene=SimpleScene(data,geometry,cfg,resolution=(960,540))
    try:
        a=scene.frame(17);b=scene.frame(22)
        assert np.array_equal(a,b)
        assert scene.history[-1]['CA_separation_A']==pytest.approx(.2721788099,abs=1e-9)
        for i,mesh in enumerate(geometry['cartoons']):assert np.array_equal(mesh.points,original[i])
    finally:scene.close()


def test_unapproved_simple_final_is_blocked():
    with pytest.raises(PermissionError):render_simple(SimpleConfig(),preview=False)
