"""Non-rendering checks for the optional interactive viewer."""
import json
import shutil
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

from src.config import Config
from src.equivalence_figures import atom_mesh
from src.interactive_viewer import InteractiveProteinViewer
from src.pipeline import load_inputs
from src.rendering import cartoon
from src.run_config import load_configuration


def _viewer_run(tmp_path, sites=(299,)):
    fixture=Path(__file__).resolve().parent/'fixtures/wdr36'
    root=tmp_path/'run'; (root/'structures').mkdir(parents=True); (root/'analysis').mkdir()
    for path in (fixture/'structures').iterdir(): shutil.copy2(path,root/'structures'/path.name)
    config=load_configuration(fixture/'config.json')
    config['output_directory']=str(root)
    proteins=load_inputs(config,root)
    summary_sites=[]
    approvals={}; fit_approvals={}
    for site in sites:
        model_site=296 if site==299 else site-3
        human_aa=proteins[0]['sequence'][site-1]; model_aa=proteins[1]['sequence'][model_site-1]
        summary_sites.append({'human_site':site,'human_aa':human_aa,'model_site':model_site,'model_aa':model_aa,
                              'status':'candidate','local_methods':{'sequence':[{'window':5,'valid':True}]}})
        transform=np.eye(4); transform[:3,3]=[float(site-298),2.,3.]
        transform_dir=root/f'analysis/sites/{human_aa}{site}/transforms'; transform_dir.mkdir(parents=True)
        json.dump({'matrix':transform.tolist()},(transform_dir/'local_sequence_5.json').open('w'))
        approvals[str(site)]=True; fit_approvals[str(site)]='local:sequence:5'
    summary={'sites':summary_sites}
    json.dump(summary,(root/'analysis/summary.json').open('w'))
    json.dump({'matrix':np.eye(4).tolist()},(root/'analysis/global_transform.json').open('w'))
    json.dump({'site_correspondence_approvals':approvals,
               'structural_fit_approvals':fit_approvals},
              (root/'decisions.json').open('w'))
    return config,root


def test_viewer_loads_saved_fit_without_rendering_and_controls_state(tmp_path):
    config,root=_viewer_run(tmp_path)
    viewer=InteractiveProteinViewer(config,root,[299],alignment='global',backend='native')
    assert viewer.selected==[299] and viewer.current_site==299
    assert np.array_equal(viewer.current_transform,np.eye(4))
    assert viewer._label_text('human',299)=='Human N299'
    assert viewer._label_text('model',299)=='C. elegans N296'
    viewer.set_visibility('model',False).set_opacity('human',.55).set_view('closeup')
    assert viewer.visible['model'] is False and viewer.opacity['human']==.55 and viewer.closeup
    viewer.reset_camera()
    assert viewer.closeup is False
    local=InteractiveProteinViewer(config,root,[299],alignment='local:sequence:5',backend='native')
    point=np.array([1.,2.,3.])
    assert np.allclose(local._model_point(point),point+[1.,2.,3.])


def test_glycine_highlight_has_real_backbone_geometry():
    fixture=Path(__file__).resolve().parent/'fixtures/wdr36'
    config=load_configuration(fixture/'config.json')
    human,_=load_inputs(config,fixture)
    residue=next(r for r in human['residues'] if r.resname=='GLY')
    cfg=type('AtomConfig',(),{'atom_radius':.23,'ca_radius':.34,'stick_radius':.095})()
    atoms,ca=atom_mesh(residue,cfg)
    assert atoms is not None and ca.n_points>0


def test_viewer_render_geometry_uses_complete_cartoon_config_for_both_proteins():
    fixture=Path(__file__).resolve().parent/'fixtures/wdr36'
    config=load_configuration(fixture/'config.json')
    proteins=load_inputs(config,fixture)
    cfg=Config(helix_width=config['rendering']['helix_width'],
               strand_width=config['rendering']['strand_width'])
    meshes=[cartoon(protein,cfg)[0] for protein in proteins]
    assert all(mesh.n_points>0 and mesh.n_cells>0 for mesh in meshes)


def test_failed_launch_closes_partial_plotter(monkeypatch):
    viewer=object.__new__(InteractiveProteinViewer)
    viewer.plotter=object()
    closed=[]
    monkeypatch.setattr(viewer,'_launch',lambda: (_ for _ in ()).throw(RuntimeError('mesh failure')))
    monkeypatch.setattr(viewer,'close',lambda: closed.append(True))
    with pytest.raises(RuntimeError,match='mesh failure'):
        viewer.launch()
    assert closed==[True]


def test_launch_builds_both_cartoon_and_highlight_meshes_without_window(tmp_path, monkeypatch):
    config,root=_viewer_run(tmp_path)

    class FakePlotter:
        def __init__(self,**kwargs):
            self.camera=SimpleNamespace(focal_point=None,position=None,parallel_scale=None)
            self.actors=[]
        def set_background(self,*args): pass
        def enable_parallel_projection(self): pass
        def enable_anti_aliasing(self,*args,**kwargs): pass
        def add_mesh(self,*args,**kwargs):
            actor=SimpleNamespace(user_matrix=None,visibility=True,
                                  prop=SimpleNamespace(opacity=1.0))
            self.actors.append(actor); return actor
        def reset_camera_clipping_range(self): pass
        def reset_camera(self): self.camera.parallel_scale=999.
        def render(self): pass
        def show(self,**kwargs): pass
        def close(self): pass

    monkeypatch.setattr('src.interactive_viewer.pv.Plotter',FakePlotter)
    viewer=InteractiveProteinViewer(config,root,[299],alignment='global',labels=False)
    viewer.launch()
    assert viewer.plotter is not None and len(viewer.plotter.actors)==6
    viewer.close()


def test_single_site_approved_local_is_permitted_interactively(tmp_path):
    config,root=_viewer_run(tmp_path)
    viewer=InteractiveProteinViewer(config,root,[299],alignment='approved_local',backend='native')
    assert viewer.mode=='single' and viewer.alignment=='approved_local'
    assert viewer.provenance['299']['identifier']=='local:sequence:5'
    viewer.set_alignment('approved_local')
    assert viewer.current_transform[:3,3].tolist()==[1.,2.,3.]


@pytest.mark.parametrize('selection,expected_mode', [([25], 'single'), ([25,75], 'sequential'), ('all', 'sequential')])
def test_approved_local_auto_resolves_single_and_multisite_modes(tmp_path,selection,expected_mode):
    config,root=_viewer_run(tmp_path,(25,75))
    viewer=InteractiveProteinViewer(config,root,selection,alignment='approved_local',mode='auto')
    assert viewer.mode==expected_mode
    assert viewer.selected==([25] if selection==[25] else [25,75])
    assert set(viewer.provenance)==set(map(str,viewer.selected))


def test_explicit_interactive_modes_and_site_alignment_switching(tmp_path):
    config,root=_viewer_run(tmp_path,(25,75))
    single=InteractiveProteinViewer(config,root,[25],alignment='approved_local',mode='single')
    assert single.mode=='single'
    sequential=InteractiveProteinViewer(config,root,[25,75],alignment='approved_local',mode='sequential')
    sequential.select_site(75)
    assert sequential.current_site==75
    assert sequential.alignment_options()==['global','approved_local']
    sequential.set_alignment('global')
    assert sequential.alignment=='global'


def test_interactive_rejects_missing_or_unapproved_local_transform(tmp_path):
    config,root=_viewer_run(tmp_path,(25,75))
    decisions=json.loads((root/'decisions.json').read_text())
    del decisions['structural_fit_approvals']['75']
    (root/'decisions.json').write_text(json.dumps(decisions))
    with pytest.raises(PermissionError):
        InteractiveProteinViewer(config,root,[25,75],alignment='approved_local',mode='auto')
    config2,root2=_viewer_run(tmp_path/'missing',(25,75))
    missing=next((root2/'analysis/sites').glob('*/transforms/local_sequence_5.json'))
    missing.unlink()
    with pytest.raises((ValueError,FileNotFoundError)):
        InteractiveProteinViewer(config2,root2,[25,75],alignment='approved_local',mode='auto')


def test_control_state_changes_preserve_camera_without_window(tmp_path,monkeypatch):
    config,root=_viewer_run(tmp_path)
    class Camera:
        focal_point=None; position=None; parallel_scale=None
    class FakePlotter:
        def __init__(self,**kwargs): self.camera=Camera(); self.actors=[]
        def set_background(self,*args): pass
        def enable_parallel_projection(self): pass
        def enable_anti_aliasing(self,*args,**kwargs): pass
        def add_mesh(self,*args,**kwargs):
            actor=SimpleNamespace(user_matrix=None,visibility=True,prop=SimpleNamespace(opacity=1.0)); self.actors.append(actor); return actor
        def reset_camera_clipping_range(self): pass
        def reset_camera(self): pass
        def render(self): pass
        def show(self,**kwargs): pass
        def close(self): pass
    monkeypatch.setattr('src.interactive_viewer.pv.Plotter',FakePlotter)
    viewer=InteractiveProteinViewer(config,root,[299],labels=False); viewer.launch()
    focus=viewer.plotter.camera.focal_point.copy()
    viewer.set_visibility('model',False).set_opacity('human',.5)
    assert np.array_equal(viewer.plotter.camera.focal_point,focus)
    viewer.close()


def test_widget_panel_callbacks_bind_to_existing_viewer(tmp_path,monkeypatch):
    config,root=_viewer_run(tmp_path)
    class FakePlotter:
        def __init__(self,**kwargs): self.camera=SimpleNamespace(focal_point=None,position=None,parallel_scale=None); self.actors=[]
        def set_background(self,*args): pass
        def enable_parallel_projection(self): pass
        def enable_anti_aliasing(self,*args,**kwargs): pass
        def add_mesh(self,*args,**kwargs):
            actor=SimpleNamespace(user_matrix=None,visibility=True,prop=SimpleNamespace(opacity=1.0)); self.actors.append(actor); return actor
        def reset_camera_clipping_range(self): pass
        def reset_camera(self): pass
        def render(self): pass
        def show(self,**kwargs): pass
        def close(self): pass
    monkeypatch.setattr('src.interactive_viewer.pv.Plotter',FakePlotter)
    viewer=InteractiveProteinViewer(config,root,[299],labels=False); viewer.launch()
    panel=viewer.control_panel()
    left=panel.children[0]
    left.children[0].value=False
    left.children[2].value=.4
    assert viewer.visible['human'] is False and viewer.opacity['human']==.4
    viewer.close()
