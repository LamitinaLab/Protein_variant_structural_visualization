"""Reusable single-site presentation film using the validated Option C scene."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

from src.animation import validate_movie
from src.final_view_options import FinalViewRenderer, ViewOptions, camera_matrix
from src.option_c_movie import OptionCScene
from src.pipeline import animation_config, fixed_simplified_scene_data, register_outputs, scene_data
from src.refined_animation import reusable_geometry
from src.structure_utils import write_json
from src.scientific_reporting import alignment_description
from tqdm.auto import tqdm


def _bright_color(value,white_fraction=.35):
    from matplotlib.colors import to_rgb
    rgb=np.array(to_rgb(value));rgb=rgb*(1-white_fraction)+white_fraction
    return '#'+''.join(f'{int(round(channel*255)):02X}' for channel in rgb)


def presentation_labels(config,report):
    """Derive wild-type residue labels and independent variant captions."""
    site=report['human_site']
    descriptor=next(item for item in config.get('variants',[config['variant']]) if item['human_residue']==site)
    human_gene=config['human']['gene'];model_gene=config['model']['gene']
    human_prefix=config['human'].get('label_prefix') or 'Human'
    model_prefix=config['model'].get('label_prefix') or 'Model organism'
    human_variants=descriptor.get('variant_notations') or [
        sub.get('human_variant') or f"{report['human_aa']}{site}{sub['human_alt']}"
        for sub in descriptor.get('substitutions',[])]
    model_variants=descriptor.get('model_variant_notations') or [
        sub.get('model_variant') for sub in descriptor.get('substitutions',[]) if sub.get('model_variant')]
    if not model_variants:
        model_variants=[f"{report['model_aa']}{report['model_site']} (wild-type position)"]
    alias_parts=[]
    for key,label in (('mature_aliases','mature protein'),('historical_aliases','historical numbering')):
        values=descriptor.get(key) or []
        if values:alias_parts.append(f"({' / '.join(values)} in {label})")
    human_lines=[' / '.join(human_variants)] if human_variants else [f"{report['human_aa']}{site} (wild-type position)"]
    if alias_parts:human_lines.append('; '.join(alias_parts))
    conclusion=('Conserved residue at a structurally corresponding position' if report['identity_conserved']
        else 'Different residues at structurally corresponding positions')
    colors=config['rendering']['protein_colors']
    return dict(names=(f'{human_prefix} {human_gene}',f'{model_prefix} {model_gene.upper()}'),
        protein_label_colors=tuple(_bright_color(color) for color in colors),
        variant_lines=(tuple(human_lines),(' / '.join(model_variants),)),
        residue_labels=(f"{human_prefix} {report['human_aa']}{site}",
            f"{model_prefix} {report['model_aa']}{report['model_site']}"),
        heading=f'{human_gene} structural comparison',
        final_annotation=conclusion)


def presentation_data(config,root,site,alignment):
    """Build scientific labels from one analyzed site, without mutation modeling."""
    root=Path(root);settings={**config,'presentation_site':site,'presentation_alignment':alignment}
    data=fixed_simplified_scene_data(scene_data(settings,root),alignment)
    reports=json.loads((root/'analysis/summary.json').read_text(encoding='utf-8'))['sites']
    report=next((item for item in reports if item['human_site']==site),None)
    if report is None:raise ValueError(f'Site {site} is absent from the validated analysis.')
    data.update(presentation_labels(config,report))
    data.update(
        alignment_caption=alignment_description(alignment),
        model_footer='Predicted wild-type AlphaFold models | '+alignment_description(alignment),
        alignment_backend=alignment_description(alignment)+'; fixed throughout',
        overview_magnification_gain=1.10,footer_font_size=30,
        draw_ca_rings=False,opaque_label_backgrounds=False,
        final_boxes=[{'box':[220,405,0,0]},{'box':[1430,475,0,0]}])
    return data


def select_final_camera(config,root,site,alignment,data):
    """Use the existing rendered visibility scan; cache its reproducible result."""
    root=Path(root)
    from src.evidence import transform_path
    report=dict(human_site=site,human_aa=data['proteins'][0]['sequence'][site-1])
    report=next(r for r in json.loads((root/'analysis/summary.json').read_text())['sites'] if r['human_site']==site)
    fit_file=transform_path(root,report,alignment)
    fit_sha=hashlib.sha256(fit_file.read_bytes()).hexdigest()
    destination=root/'analysis/visualization'/f'{site}_{alignment.replace(":","_")}_presentation_camera.json'
    if destination.exists():
        saved=json.loads(destination.read_text(encoding='utf-8'))
        if saved.get('fit_sha256')!=fit_sha:
            raise ValueError(f'Cached camera selection uses a different saved transform: {destination}')
        return saved
    options=ViewOptions(resolution=(960,540),magnification_gain=1.2,
        azimuths=(0.,60.,120.,180.,240.,300.),elevations=(-30.,0.,15.))
    camera_cfg=animation_config(config,simplified=True)
    renderer=FinalViewRenderer(options,data=data,cfg=camera_cfg);scans=[]
    try:
        for azimuth in options.azimuths:
            for elevation in options.elevations:
                matrix=camera_matrix(renderer.baseline,azimuth,elevation)
                try:renderer.orient(matrix)
                except ValueError:continue
                score,_=renderer.visibility()
                scans.append(dict(azimuth=azimuth,elevation=elevation,matrix=matrix.tolist(),**score))
    finally:renderer.close()
    if len(scans)<12:raise ValueError('Fewer than 12 unclipped camera views; reduce close-up magnification.')
    best=max(scans,key=lambda row:(row['minimum_CA_visibility'],row['minimum_residue_visibility'],
        row['projected_CA_separation_px']))
    selection=dict(matrix=best['matrix'],parallel_scale=camera_cfg.global_close_scale/options.magnification_gain,
        azimuth=best['azimuth'],elevation=best['elevation'],
        method='Rendered residue and C-alpha visibility scan',fit=f'Saved {alignment} transform only',
        fit_sha256=fit_sha,views_examined=len(scans),full_sweep=scans)
    destination.parent.mkdir(parents=True,exist_ok=True)
    write_json(destination,selection)
    return selection


def render_presentation_movie(config,root,site,alignment,path,preview=True):
    """Render only the requested MP4; existing outputs are never overwritten."""
    root=Path(root);path=Path(path)
    if path.exists():raise FileExistsError(f'Existing movie preserved: {path}')
    if path.parent.resolve()!=(root/'movies').resolve():
        raise ValueError('Presentation movie must be saved in this run\'s movies directory.')
    data=presentation_data(config,root,site,alignment)
    selection=select_final_camera(config,root,site,alignment,data)
    data['final_view_selection']=selection
    cfg=animation_config(config,simplified=True)
    cfg.global_close_scale=selection['parallel_scale']
    cfg.close_magnification=cfg.neighborhood_radius*.68/selection['parallel_scale']
    a=config['animation'];resolution=tuple(a['preview_resolution'] if preview else a['resolution'])
    fps=a['preview_fps'] if preview else a['fps']
    scene=OptionCScene(data,reusable_geometry(data,cfg),cfg,resolution=resolution)
    path.parent.mkdir(parents=True,exist_ok=True)
    try:
        with imageio.get_writer(path,format='FFMPEG',fps=fps,codec='libx264',pixelformat='yuv420p',
            macro_block_size=1,output_params=['-crf',str(20 if preview else a['crf']),
                '-preset','medium','-movflags','+faststart','-an']) as writer:
            hold=None
            for frame in tqdm(range(round(cfg.duration*fps)),desc='Presentation preview' if preview else 'Presentation movie'):
                seconds=frame/fps
                if seconds>=sum(cfg.phases[:-1]):
                    if hold is None:hold=scene.frame(sum(cfg.phases[:-1]))
                    image=hold
                else:image=scene.frame(seconds)
                writer.append_data(image)
    finally:scene.close()
    result=validate_movie(path,resolution,fps,cfg.duration)
    result.update(camera_selection={'azimuth':selection['azimuth'],'elevation':selection['elevation']},
        alignment=f'Saved {alignment} transform',final_hold_seconds=cfg.phases[-1])
    write_json(path.with_suffix('.validation.json'),result)
    if not preview and not config.get('_defer_registration'):register_outputs(config,root,[path],'approved_movies')
    return result
