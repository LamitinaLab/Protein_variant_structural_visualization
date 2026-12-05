"""Reusable fixed-fit figures and presentation movies for multiple target sites."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pandas as pd
import pyvista as pv
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from src.animation import smooth, validate_movie
from src.config import Config
from src.equivalence_figures import atom_mesh
from src.pipeline import load_inputs, register_outputs
from src.rendering import cartoon, font


def _site_reports(root):
    summary=json.loads((Path(root)/'analysis/summary.json').read_text(encoding='utf-8'))
    if 'sites' not in summary:raise ValueError('Multisite visualization requires per-site analysis output.')
    return {r['human_site']:r for r in summary['sites']}


def select_sites(config,root,selected='all',mode='auto',alignment='auto'):
    reports=_site_reports(root)
    unresolved=[n for n,r in reports.items() if r.get('status')=='unresolved']
    if selected=='all':selected=[n for n in reports if n not in unresolved]
    else:
        selected=list(selected)
        blocked=[n for n in selected if n in unresolved]
        if blocked:raise ValueError(f'Cannot visualize unresolved correspondences: {blocked}.')
    if not selected or len(selected)!=len(set(selected)) or any(x not in reports for x in selected):
        raise ValueError(f'Select one or more analyzed human sites from {list(reports)}.')
    mode=('single' if len(selected)==1 else 'sequential') if mode=='auto' else mode
    if mode not in ('single','simultaneous','sequential'):raise ValueError('Movie mode must be single, simultaneous, or sequential.')
    if mode=='single' and len(selected)!=1:raise ValueError('Single mode requires exactly one selected site.')
    if mode!='single' and len(selected)<2:raise ValueError(f'{mode} mode requires two or more selected sites.')
    alignment='global' if alignment=='auto' else alignment
    from src.evidence import load_transform
    for n in selected:load_transform(root,reports[n],alignment)
    if mode=='simultaneous' and alignment!='global':raise ValueError('Simultaneous views require one shared global transformation.')
    if mode!='single' and alignment not in ('global','local'):
        raise ValueError('Explicit source/window and domain transformations require a single-site view.')
    if mode=='sequential' and alignment=='local':
        site_settings=config.get('visualization',{}).get('site_alignments',{})
        for n in selected:
            label=f'{reports[n]["human_aa"]}{n}'
            if site_settings.get(label)!='local':
                raise ValueError(f'{label}: sequential local view requires an explicit site-specific local selection in YAML.')
    return selected,mode,alignment


def movie_duration(mode,count):
    return 22.0+(7.0*(count-1) if mode=='sequential' else 0.0)


class MultiSiteScene:
    """Two wild-type monomer meshes, with one saved rigid fit per labeled view."""
    def __init__(self,config,root,selected,mode,alignment,resolution):
        self.config=config;self.root=Path(root);self.selected=selected;self.mode=mode;self.alignment=alignment
        self.resolution=tuple(resolution);self.reports=_site_reports(root)
        from src.presentation_movie import presentation_labels
        self.site_labels={n:presentation_labels(config,self.reports[n]) for n in selected}
        self.proteins=load_inputs(config,root,fetch=False)
        self.global_fit=np.asarray(json.loads((self.root/'analysis/global_transform.json').read_text())['matrix'],float)
        from src.evidence import load_transform
        self.local_fits=({n:np.asarray(load_transform(root,self.reports[n],alignment)['matrix'],float) for n in selected}
                         if alignment!='global' else {})
        r=config['rendering'];self.colors=r['protein_colors'];self.highlights=r['highlight_colors'];self.background=r['background']
        cfg=Config(helix_width=r['helix_width'],strand_width=r['strand_width'])
        self.plotter=pv.Plotter(off_screen=True,window_size=self.resolution,lighting='three lights')
        p=self.plotter;p.set_background(self.background);p.enable_parallel_projection();p.enable_anti_aliasing('msaa',multi_samples=4)
        p.renderer.SetViewport(0,.13,1,.83)
        self.cartoons=[];self.atom_actors={}
        for side,protein in enumerate(self.proteins):
            self.cartoons.append(p.add_mesh(cartoon(protein,cfg)[0],color=self.colors[side],opacity=.9,
                smooth_shading=True,ambient=.38,specular=.25))
            for n in selected:
                report=self.reports[n];position=n if side==0 else report['model_site']
                atoms,ca=atom_mesh(protein['residues'][position-1],type('AtomConfig',(),
                    {'atom_radius':r['atom_radius'],'ca_radius':r['ca_radius'],'stick_radius':r['stick_radius']})())
                self.atom_actors[(side,n)]=[p.add_mesh(atoms,color=self.highlights[side],smooth_shading=True,
                    ambient=.45,specular=.4),p.add_mesh(ca,color=self.highlights[side],smooth_shading=True,ambient=.45)]
        h,w=self.proteins;g=self.global_fit
        all_ca=np.vstack([h['ca'],w['ca']@g[:3,:3].T+g[:3,3]])
        self.center=(all_ca.min(0)+all_ca.max(0))/2
        core=h['ca'][h['plddt']>=70];_,_,axes=np.linalg.svd(core-core.mean(0));basis=axes[[1,0,2]].T
        if np.linalg.det(basis)<0:basis[:,2]*=-1
        self.basis=basis.T
        oriented=(all_ca-self.center)@basis
        self.separation=float(np.ptp(oriented[:,0])+15)
        aspect=self.resolution[0]/(self.resolution[1]*.70)
        self.overview_scale=max(np.ptp(oriented[:,1])*.60,(self.separation+2*np.max(np.linalg.norm(oriented,axis=1)))/aspect*.56)/1.10
        self.close_scale=11.0
        p.show(auto_close=False,interactive=False)

    def close(self):self.plotter.close()

    def _target(self,n,fit):
        r=self.reports[n];h,w=self.proteins
        a=h['ca'][n-1];b=(fit@np.r_[w['ca'][r['model_site']-1],1])[:3]
        return (a+b)/2

    def _state(self,t):
        count=len(self.selected)
        if self.mode=='single':count=1
        if t<13:
            focus=self.center;scale=self.overview_scale;visible=self.selected;opacity=smooth((t-9)/2)
            current=None
        elif self.mode=='simultaneous':
            focus=self.center;scale=self.overview_scale;visible=self.selected;opacity=1;current=None
        else:
            if t<17:
                current=self.selected[0];u=smooth((t-13)/4)
                focus=(1-u)*self.center+u*self._target(current,self.global_fit)
                scale=(1-u)*self.overview_scale+u*self.close_scale
            else:
                leg=min((1+int((t-22)//7) if self.mode=='sequential' and t>=22 else 0),count-1)
                current=self.selected[leg];visible=[current]
                elapsed=(t-22)-7*(leg-1) if leg else 5
                if leg and elapsed<2:
                    previous=self.selected[leg-1];visible=[previous,current];u=smooth(elapsed/2)
                    focus=(1-u)*self._target(previous,self.global_fit)+u*self._target(current,self.global_fit)
                    scale=self.close_scale*(1+0.35*np.sin(np.pi*u))
                else:focus=self._target(current,self.global_fit);scale=self.close_scale
            if t<17:visible=[current]
            opacity=1
        spread=1-smooth((t-5)/4)
        rotation=Rotation.from_rotvec([0,np.deg2rad(min(t,17)*12),0]).as_matrix()@self.basis
        return dict(focus=focus,scale=scale,visible=visible,opacity=opacity,spread=spread,rotation=rotation,current=current)

    def frame(self,t,force=None):
        state=self._state(t)
        if force=='overview':state.update(focus=self.center,scale=self.overview_scale,visible=self.selected,
            opacity=1,spread=0,current=None)
        elif isinstance(force,int):
            state.update(focus=self._target(force,self.global_fit),scale=self.close_scale,
                visible=[force],opacity=1,spread=0,current=force)
        fit=self.local_fits[self.selected[0]] if self.mode=='single' and self.alignment!='global' else self.global_fit
        local_transition=self.mode=='sequential' and t>=22 and (t-22)%7<2
        if self.alignment=='local' and state['current'] is not None and self.mode=='sequential' and not local_transition:
            fit=self.local_fits[state['current']]
        if fit is not self.global_fit and state['current'] is not None:
            target=self._target(state['current'],fit)
            if self.mode=='single' and 13<=t<17:
                u=smooth((t-13)/4);state['focus']=(1-u)*self.center+u*target
            else:state['focus']=target
        q=state['rotation'];spread=state['spread']
        for side in (0,1):
            transform=np.eye(4);base=np.eye(4) if side==0 else fit
            transform[:3,:3]=q@base[:3,:3]
            transform[:3,3]=q@(base[:3,3]-self.center)+np.array([(-.5 if side==0 else .5)*self.separation*spread,0,0])
            self.cartoons[side].user_matrix=transform
            self.cartoons[side].prop.opacity=.9 if state['current'] is None else .30
            for n in self.selected:
                for actor in self.atom_actors[(side,n)]:
                    actor.user_matrix=transform;actor.visibility=n in state['visible'] and state['opacity']>0
                    actor.prop.opacity=state['opacity'] if n in state['visible'] else 0
        focus=q@(state['focus']-self.center)
        if state['current'] is None:
            points=np.vstack([protein['ca']@np.asarray(self.cartoons[side].user_matrix)[:3,:3].T+
                np.asarray(self.cartoons[side].user_matrix)[:3,3]-focus for side,protein in enumerate(self.proteins)])
            aspect=self.resolution[0]/(self.resolution[1]*.70)
            state['scale']=max(state['scale'],(np.max(np.abs(points[:,1]))+2.2)/.98,
                (np.max(np.abs(points[:,0]))+2.2)/(aspect*.95))
        p=self.plotter;p.camera.position=focus+np.array([0,0,450]);p.camera.focal_point=focus
        p.camera.up=(0,1,0);p.camera.parallel_scale=float(state['scale']);p.reset_camera_clipping_range();p.render()
        image=Image.fromarray(p.screenshot(return_img=True)[:,:,:3]);draw=ImageDraw.Draw(image)
        width,height=self.resolution;factor=height/1080
        draw.rectangle((0,0,width,int(np.ceil(.17*height))+1),fill=self.background)
        draw.rectangle((0,int(np.floor(.87*height))-1,width,height),fill=self.background)
        def label(x,y,value,size,color='white'):
            draw.text((int(x*factor),int(y*factor)),value,font=font(max(10,size*factor)),fill=color)
        label(40,20,f'{self.config["human"]["gene"]} and {self.config["model"]["gene"]} structural comparison',44)
        from src.scientific_reporting import alignment_description
        caption=alignment_description('global' if fit is self.global_fit else self.alignment)
        label(40,78,caption,26,'#CAD4DF')
        if t<13 and force is None:
            progress=1-state['spread'];base=self.site_labels[self.selected[0]]
            for side,name in enumerate(base['names']):
                x=(270 if side==0 else 1130)*(1-progress)+(40 if side==0 else 390)*progress
                label(x,128,name,44-12*progress,base['protein_label_colors'][side])
            for side in (0,1):
                lines=[]
                for n in self.selected:
                    lines.extend(self.site_labels[n]['variant_lines'][side])
                for index,line in enumerate(dict.fromkeys(lines)):
                    if index>=2:break
                    label(40 if side==0 else 1080,945+36*index,line,28,base['protein_label_colors'][side])
        elif state['current'] is not None:
            n=state['current'];labels=self.site_labels[n]
            for side,text_value in enumerate(labels['residue_labels']):
                protein=self.proteins[side];position=n if side==0 else self.reports[n]['model_site']
                matrix=np.asarray(self.cartoons[side].user_matrix)
                point=(matrix@np.r_[protein['ca'][position-1],1])[:3]
                renderer=p.renderer;renderer.SetWorldPoint(*point,1);renderer.WorldToDisplay()
                xx,yy,_=renderer.GetDisplayPoint();anchor=(xx,height-yy)
                desired=(220 if side==0 else 1430,405 if side==0 else 475)
                size=max(10,round(47*factor));face=font(size)
                box=draw.textbbox((0,0),text_value,font=face)
                target=(max(10,min(desired[0]*factor,width-(box[2]-box[0])-10)),desired[1]*factor)
                color=self.highlights[side]
                draw.line([anchor,target],fill=color,width=max(1,round(2*factor)))
                draw.text(target,text_value,font=face,fill=color)
        if t>=movie_duration(self.mode,len(self.selected))-5 or force is not None:
            conclusion=(self.site_labels[state['current']]['final_annotation'] if state['current'] is not None else
                ('Conserved residues at structurally corresponding positions' if all(
                    self.reports[n]['identity_conserved'] for n in self.selected) else
                    'Different residues at structurally corresponding positions'))
            label(40,945,conclusion,39)
        label(40,1032,'Predicted wild-type AlphaFold models',30,'#CAD4DF')
        return np.asarray(image)


def _filename(config,mode,sites,kind,suffix):
    mode=mode.replace(':','_')
    tokens='_'.join(str(n) for n in sites)
    if len(tokens)>60:tokens='_'.join(str(n) for n in sites[:3])+'_'+hashlib.sha256(tokens.encode()).hexdigest()[:12]
    revision=config.get('_visualization_revision',1)
    tag=f'__r{revision:03d}' if revision>1 else ''
    return f'{config["run_id"]}_{mode}_{tokens}_{kind}{tag}.{suffix}'


def movie_output_name(config,mode,sites,alignment,preview):
    stage='preview' if preview else 'final'
    if mode=='single' and config['animation']['movie_type']=='simplified':
        stage=f'presentation_{stage}_v2'
    return _filename(config,f'{mode}_{alignment}',sites,stage,'mp4')


def generate_multisite_figures(config,root,selected='all',mode='auto',alignment='auto'):
    selected,mode,alignment=select_sites(config,root,selected,mode,alignment)
    root=Path(root);out=root/'figures';out.mkdir(exist_ok=True)
    scene=MultiSiteScene(config,root,selected,mode,alignment,(1920,1080));paths=[]
    try:
        overview=out/_filename(config,f'{mode}_{alignment}',selected,'overview','png')
        if overview.exists():raise FileExistsError(f'Figure exists: {overview}')
        Image.fromarray(scene.frame(17,force='overview')).save(overview);paths.append(overview)
        for n in selected:
            path=out/_filename(config,f'{mode}_{alignment}',selected,f'closeup_{n}','png')
            if path.exists():raise FileExistsError(f'Figure exists: {path}')
            Image.fromarray(scene.frame(22,force=n)).save(path);paths.append(path)
    finally:scene.close()
    paths.extend(_sequence_panels(config,root,selected,mode,alignment))
    if not config.get('_defer_registration'):register_outputs(config,root,paths,'final_figures')
    return paths


def _sequence_panels(config,root,selected,mode,alignment):
    import matplotlib.pyplot as plt
    columns=pd.read_csv(Path(root)/'analysis/alignment_columns.csv')
    reports=_site_reports(root);paths=[]
    for n in selected:
        nearby=columns.index[(columns.human_residue>=n-14)&(columns.human_residue<=n+14)]
        start=max(0,int(nearby[0])-2);end=min(len(columns),int(nearby[-1])+3)
        section=columns.iloc[start:end]
        hh=''.join(section.human_aa);ww=''.join(section.model_aa)
        fig,ax=plt.subplots(figsize=(15,3.5),facecolor='#101820');ax.set_facecolor('#101820');ax.axis('off')
        ax.set_xlim(-6,len(hh)+1);ax.set_ylim(-.6,3.1)
        ax.text(-5.7,2.65,f'{config["human"]["gene"]} {reports[n]["human_aa"]}{n} / {config["model"]["gene"]} {reports[n]["model_aa"]}{reports[n]["model_site"]}',
            color='white',fontsize=18)
        ax.text(-5.5,1.75,'Human',color='#73B8FF',fontsize=13)
        ax.text(-5.5,.75,config['model'].get('label_prefix',config['model']['species']),color='#FFB36A',fontsize=13)
        target_col=int(np.flatnonzero(section.human_residue.to_numpy()==n)[0])
        for index,(human_aa,model_aa) in enumerate(zip(hh,ww)):
            color='#F3E329' if index==target_col else ('#7054A0' if human_aa==model_aa and human_aa!='-' else '#474C56')
            for y,aa in ((1.75,human_aa),(.75,model_aa)):
                ax.text(index+.5,y,aa,ha='center',va='center',fontfamily='monospace',fontsize=14,
                    fontweight='bold' if index==target_col else 'normal',color='white' if index!=target_col else '#101820',
                    bbox=dict(boxstyle='square,pad=.17',facecolor=color,edgecolor='none'))
        ax.annotate('',xy=(target_col+.5,2.0),xytext=(target_col+.5,2.42),
            arrowprops=dict(arrowstyle='->',color='#F3E329',lw=1.5))
        ax.text(-5.5,-.25,'Purple = identical · gray = nonidentical or gap · yellow = target',color='#CAD4DF',fontsize=11)
        path=Path(root)/'figures'/_filename(config,f'{mode}_{alignment}',selected,f'sequence_{n}','png')
        for suffix in ('png','svg','pdf'):
            target=path.with_suffix('.'+suffix)
            if target.exists():raise FileExistsError(f'Figure exists: {target}')
            fig.savefig(target,dpi=240,facecolor=fig.get_facecolor(),bbox_inches='tight');paths.append(target)
        plt.close(fig)
    return paths


def render_multisite_movie(config,root,selected='all',mode='auto',alignment='auto',preview=True,path_override=None):
    selected,mode,alignment=select_sites(config,root,selected,mode,alignment)
    root=Path(root);out=root/'movies';out.mkdir(exist_ok=True)
    path=Path(path_override) if path_override is not None else out/movie_output_name(config,mode,selected,alignment,preview)
    if path.parent.resolve()!=out.resolve():raise ValueError('Movie must stay in the run movies directory.')
    if path.exists():raise FileExistsError(f'Movie exists: {path}')
    if mode=='single' and config['animation']['movie_type']=='simplified':
        from src.presentation_movie import render_presentation_movie
        return render_presentation_movie(config,root,selected[0],alignment,path,preview)
    a=config['animation'];resolution=tuple(a['preview_resolution'] if preview else a['resolution']);fps=a['preview_fps'] if preview else a['fps']
    duration=movie_duration(mode,len(selected));scene=MultiSiteScene(config,root,selected,mode,alignment,resolution)
    try:
        with imageio.get_writer(path,format='FFMPEG',fps=fps,codec='libx264',pixelformat='yuv420p',macro_block_size=1,
            output_params=['-crf',str(20 if preview else a['crf']),'-movflags','+faststart','-an']) as writer:
            for i in range(round(duration*fps)):writer.append_data(scene.frame(i/fps))
    finally:scene.close()
    result=validate_movie(path,resolution,fps,duration)
    if not preview and not config.get('_defer_registration'):register_outputs(config,root,[path],'approved_movies')
    return result
