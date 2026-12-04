import numpy as np
from src.option_c_movie import OptionCScene,selected_configuration
from src.simple_presentation import SimpleConfig,SimpleScene,load_local_scene_data,reusable_geometry


def test_opening_pixels_unchanged_and_selected_hold_has_clear_labels():
    cfg,selection=selected_configuration();data=load_local_scene_data();geometry=reusable_geometry(data,cfg)
    original=SimpleScene(data,geometry,SimpleConfig(),resolution=(960,540))
    revised=OptionCScene(data,geometry,cfg,resolution=(960,540))
    try:
        for t in [0,5,9,12.9,13]:assert np.array_equal(original.frame(t),revised.frame(t))
        for t in (13.1,14,15,16,16.9,16.9333333333):revised.frame(t)
        hold=revised.frame(17)
        for t in (17+1/15,18,20,22):assert np.array_equal(hold,revised.frame(t))
        assert all(not actor.visibility for actor in revised.actors)
        assert all(actor.visibility for actor,mesh in revised.tubes)
        pixels=hold.astype(float);r,g,b=pixels[:,:,0],pixels[:,:,1],pixels[:,:,2]
        context=((b>r*1.3)&(b>g*1.2)&(b>70))|((r>b*1.5)&(r>g*1.1)&(r>70))
        assert context.sum()>1000, 'Selected tube context must remain visible.'
        assert all(row['maximum_overlap_pixels']==0 for row in revised.label_checks)
        assert np.array_equal(revised.shared_view(17),np.array(selection['matrix']))
        # Frame previews remain independent of previous rendering order.
        assert np.array_equal(original.frame(9),revised.frame(9))
    finally:original.close();revised.close()


def test_camera_transition_is_continuous_and_alignment_is_constant():
    cfg,selection=selected_configuration();data=load_local_scene_data();geometry=reusable_geometry(data,cfg)
    scene=OptionCScene(data,geometry,cfg,resolution=(960,540))
    try:
        for boundary in (13,17):
            assert np.allclose(scene.shared_view(boundary-1e-7),scene.shared_view(boundary+1e-7),atol=1e-5)
        for t in np.linspace(0,22,30):
            q=scene.shared_view(t)
            assert np.allclose(q@q.T,np.eye(3),atol=1e-10)
            assert np.isclose(np.linalg.det(q),1)
            assert np.array_equal(scene.timeline.state(t)['alignment'],data['fits']['local']['matrix'])
    finally:scene.close()
