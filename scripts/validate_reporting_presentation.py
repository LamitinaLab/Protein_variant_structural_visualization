"""Cached method-equivalence checks and one isolated, approved preview export."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import imageio.v2 as imageio
from tqdm.auto import tqdm
from src.multisite import _local_fit,LocalFitError
from src.pipeline import load_inputs,animation_config
from src.run_config import load_configuration,configuration_template
from src.scientific_reporting import summary_markdown
from src.yaml_workflow import figures_and_preview
from src.presentation_movie import presentation_data,select_final_camera
from src.option_c_movie import OptionCScene
from src.refined_animation import reusable_geometry

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def check_cached_numerics(cache):
    counts={'windows':0,'fitted_windows':0,'numeric_comparisons':0};maximum=0.
    keys=('initial_candidate_residues','initial_candidate_atoms','confidence_filtered_residues',
        'confidence_filtered_atoms','target_excluded_residues','target_excluded_atoms',
        'outlier_rejected_residues','retained_residues','retained_atoms','initial_rmsd_A',
        'final_rmsd_A','held_out_target_CA_distance_A','retention_fraction')
    for root in tqdm(sorted(cache.iterdir()),desc='Cached benchmark equivalence'):
        if not root.is_dir():continue
        config=load_configuration(root/'config.json');h,w=load_inputs(config,root)
        sc={**configuration_template()['structural'],**config['structural']}
        pairs=pd.read_csv(root/'analysis/residue_correspondence.csv')[['human_residue','model_residue']].to_numpy(int)-1
        tm=pd.read_csv(root/'analysis/independent_correspondence.csv')[['human_residue','model_residue']].dropna().to_numpy(int)-1
        common=set(map(tuple,tm));cons=np.asarray([p for p in pairs if tuple(p) in common],int).reshape(-1,2)
        summary=json.loads((root/'analysis/summary.json').read_text())
        for site in summary['sites']:
            for source,rows in site['local_methods'].items():
                for expected in rows:
                    counts['windows']+=1
                    if site['model_site'] is None:continue
                    counts['fitted_windows']+=1
                    p={'sequence':pairs,'tm_align':tm,'consensus':cons}[source]
                    p=p[abs(p[:,0]-(site['human_site']-1))<=expected['window']]
                    alternative=site['independent_model_site'] if sc['exclude_independent_candidate'] and site['independent_model_site']!=site['model_site'] else None
                    try:
                        result=_local_fit((h,w),p,(site['human_site']-1,site['model_site']-1),sc,expected['window'],alternative)['fit']
                        assert expected['valid']
                    except LocalFitError as exc:
                        result=exc.diagnostics;assert not expected['valid'];assert str(exc)==expected['rejection_reason']
                    for key in keys:
                        before=expected.get(key);after=result.get(key)
                        if before is None:assert after is None,(root,key,before,after)
                        else:
                            delta=abs(before-after);maximum=max(maximum,delta)
                            assert np.isclose(before,after,atol=1e-10,rtol=0),(root,key,before,after)
                            counts['numeric_comparisons']+=1
    return {**counts,'maximum_absolute_difference':maximum}

def main():
    p=argparse.ArgumentParser();p.add_argument('destination',type=Path)
    p.add_argument('--manual',type=Path,default=Path('runs/PDHA1_R378_methodology_v3_manual'))
    args=p.parse_args();root=args.destination
    if root.exists():raise FileExistsError('Choose a fresh isolated output directory.')
    root.mkdir(parents=True);manual=args.manual
    originals={str(f):sha(f) for f in list(manual.glob('*.json'))+list((manual/'movies').glob('*'))+
        list(Path('benchmarks/methodology_v3.0.0').glob('*')) if f.is_file()}
    equivalence=check_cached_numerics(Path('.cache/methodology_v3_validation'))
    for directory in ('analysis','structures'):shutil.copytree(manual/directory,root/directory)
    for name in ('config.json','decisions.json','resolved_config.yaml','archive_payload.json'):
        shutil.copy2(manual/name,root/name)
    for directory in ('movies','figures'):(root/directory).mkdir()
    config=load_configuration(root/'config.json');summary=json.loads((root/'analysis/summary.json').read_text())
    (root/'analysis/summary.md').write_text(summary_markdown(summary,pd.read_csv(root/'analysis/substitution_interpretation.csv')),encoding='utf-8')
    # The saved final camera is reused, preserving the approved side-chain view.
    data=presentation_data(config,root,378,'local:tm_align:5')
    selection=select_final_camera(config,root,378,'local:tm_align:5',data);data['final_view_selection']=selection
    cfg=animation_config(config,simplified=True);cfg.global_close_scale=selection['parallel_scale']
    cfg.close_magnification=cfg.neighborhood_radius*.68/selection['parallel_scale']
    scene=OptionCScene(data,reusable_geometry(data,cfg),cfg,resolution=tuple(config['animation']['preview_resolution']))
    margins=[]
    try:
        for t in tqdm(np.arange(0,13+1e-9,1/config['animation']['preview_fps']),desc='Overview rotation/convergence bounds'):
            scene.frame(float(t))
            # Full ribbon geometry, not only C-alpha positions, must fit the molecular viewport.
            for actor,mesh in zip(scene.actors,scene.meshes):
                matrix=np.asarray(actor.user_matrix);world=mesh.points@matrix[:3,:3].T+matrix[:3,3]
                focus=np.asarray(scene.plotter.camera.focal_point);scale=scene.plotter.camera.parallel_scale
                aspect=scene.resolution[0]/(scene.resolution[1]*.70)
                margins.extend([float(scale-np.max(abs(world[:,1]-focus[1]))),
                    float(scale*aspect-np.max(abs(world[:,0]-focus[0])))])
        assert min(margins)>0,f'Clipping detected: {min(margins)}'
    finally:scene.close()
    result=figures_and_preview(root,[378],'single','local:tm_align:5',make_figures=False,make_preview=True)
    movie=next((root/'movies').glob('*.mp4'));reader=imageio.get_reader(movie);fps=reader.get_meta_data()['fps']
    frames=[]
    for i,t in enumerate([0,5,9,12,17]):
        im=Image.fromarray(reader.get_data(round(t*fps)));im.save(root/f'comparison_frame_{t:02d}.png')
        im.thumbnail((640,360));frames.append(im)
    reader.close();sheet=Image.new('RGB',(1280,1080),'#101820')
    for i,im in enumerate(frames):sheet.paste(im,((i%2)*640,(i//2)*360))
    sheet.save(root/'updated_contact.png')
    assert all(sha(Path(path))==digest for path,digest in originals.items()),'Protected source file changed'
    validation=dict(numerical_equivalence=equivalence,minimum_overview_geometry_margin_A=min(margins),
        source_files_unchanged=True,preview=result['preview'],preview_path=str(movie))
    (root/'usability_validation.json').write_text(json.dumps(validation,indent=2),encoding='utf-8')
    print(json.dumps(validation,indent=2))

if __name__=='__main__':main()
