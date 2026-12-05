"""Apply selected final view C only after 13 s; render a review preview.

The saved local transform stays constant. Camera correction uses quaternion
SLERP; reusable ribbons fade out while prebuilt thin backbone tubes fade in.
"""
from pathlib import Path
from dataclasses import asdict
import hashlib,json,time,subprocess
import numpy as np
import pandas as pd
import pyvista as pv
from scipy.spatial.transform import Rotation,Slerp
from scipy.ndimage import binary_dilation
from PIL import Image,ImageDraw
import imageio.v2 as imageio
import imageio_ffmpeg
from tqdm.auto import tqdm
from src.simple_presentation import SimpleConfig,SimpleScene,load_local_scene_data
from src.refined_animation import reusable_geometry
from src.animation import smooth,validate_movie
from src.rendering import font
from src.structure_utils import write_json

RECORD=Path('output/analysis/simplified_option_C')


def selected_configuration():
    cfg=SimpleConfig(**json.loads(Path('output/analysis/simplified_presentation/configuration.json').read_text()))
    selected=json.loads(Path('output/analysis/final_view_options/selected_camera.json').read_text())
    cfg.global_close_scale=selected['parallel_scale']
    cfg.preview_filename='PNPT1_V642_E615_presentation_C_preview.mp4'
    cfg.final_approved=False
    return cfg,selected


class OptionCScene(SimpleScene):
    def __init__(self,data,geometry,cfg=None,resolution=None):
        cfg=cfg or selected_configuration()[0]
        super().__init__(data,geometry,cfg,resolution)
        self.selection=data.get('final_view_selection') or selected_configuration()[1]
        self.chosen_view=np.array(self.selection['matrix'])
        self.correction=Slerp([0,1],Rotation.from_matrix(np.array([np.eye(3),self.chosen_view@self.final_view.T])))
        self._blend=0.;self.tubes=[];self.tube_rgba=[];self.label_checks=[];self.previous_boxes=None
        self.final_boxes=data.get('final_boxes') or next(c for c in json.loads(Path('output/analysis/final_view_options/candidate_views.json').read_text()) if c['candidate']=='C')['labels']
        m=data['fits']['local']['matrix'];h,w=data['proteins']
        hi,wi=data.get('site',(641,614))
        ca=np.array([h['ca'][hi],(m@np.r_[w['ca'][wi],1])[:3]]);mid=ca.mean(0)
        self.atom_info=[];self.bonds=[]
        for i,p in enumerate(data['proteins']):
            cuts=np.flatnonzero(np.linalg.norm(np.diff(p['ca'],axis=0),axis=1)>4.5)+1
            pieces=[pv.Spline(p['ca'][indices],n_points=len(indices)*6).tube(radius=.10,n_sides=12)
                    for indices in np.split(np.arange(len(p['ca'])),cuts) if len(indices)>=2]
            mesh=pv.merge(pieces,merge_points=False)
            a=np.eye(4) if i==0 else m
            aligned=mesh.points@a[:3,:3].T+a[:3,3]
            distance=np.linalg.norm(aligned-mid,axis=1)
            u=np.clip((distance-8.)/7.,0,1)
            alpha=.35*(1-u*u*(3-2*u));alpha[distance>=15]=0
            rgba=np.empty((mesh.n_points,4),dtype=np.uint8);rgba[:,:3]=pv.Color(cfg.protein_colors[i]).int_rgb
            rgba[:,3]=np.round(alpha*255).astype(np.uint8);mesh['rgba']=rgba.copy()
            actor=self.plotter.add_mesh(mesh,scalars='rgba',rgb=True,smooth_shading=True,ambient=.38,specular=.25)
            actor.visibility=False;self.tubes.append((actor,mesh));self.tube_rgba.append(rgba)
            residue=p['residues'][data.get('site',(641,614))[i]]
            atoms=[atom for atom in residue if atom.element!='H'];self.atom_info.append(atoms)
            cov=dict(C=.76,O=.66,N=.71,S=1.05)
            self.bonds.append([(j,k) for j,aa in enumerate(atoms) for k,bb in enumerate(atoms[j+1:],j+1)
                if .4<np.linalg.norm(aa.coord-bb.coord)<cov.get(aa.element,.76)+cov.get(bb.element,.76)+.4])

    def shared_view(self,t):
        state=self.timeline.state(t)
        old=self.view_correction([state['view_adjustment']]).as_matrix()[0]@self.nominal_view(t)
        a,b,c,d,e=np.cumsum(self.cfg.phases)
        blend=smooth((t-c)/(d-c))
        if t>=d:return self.chosen_view.copy()
        return self.correction([blend]).as_matrix()[0]@old

    def frame(self,t,preset=None,shared_view=None):
        start,end=np.cumsum(self.cfg.phases)[2:4]
        self._blend=smooth((t-start)/(end-start))
        if t<=start:
            for actor,mesh in self.tubes:actor.visibility=False
            for actor in self.actors:actor.visibility=True
            for actor in self.ca_actors:actor.prop.specular=.5
            return super().frame(t,preset,shared_view)
        return super().frame(t,preset,self.shared_view(t))

    def protect_atoms(self):
        w,h=self.resolution;s=h/1080;mask=Image.new('1',(w,h),0);draw=ImageDraw.Draw(mask)
        pixels_per_A=h*.70/(2*self.plotter.camera.parallel_scale)
        positions=[]
        for i,atoms in enumerate(self.atom_info):
            matrix=np.asarray(self.actors[i].user_matrix)
            projected=[self.project((matrix@np.r_[a.coord,1])[:3]) for a in atoms];positions.append(projected)
            for a,point in zip(atoms,projected):
                radius=(self.cfg.ca_radius if a.name=='CA' else self.cfg.atom_radius)*pixels_per_A+2*s
                draw.ellipse((point[0]-radius,point[1]-radius,point[0]+radius,point[1]+radius),fill=1)
            for j,k in self.bonds[i]:draw.line([tuple(projected[j]),tuple(projected[k])],fill=1,width=max(1,round(2*self.cfg.stick_radius*pixels_per_A)))
        return binary_dilation(np.array(mask),iterations=max(1,round(8*s)))

    def clear_box(self,desired,width,height,obstacle,occupied):
        w,h=self.resolution;s=h/1080
        offsets=[(0,0)]+[(r*np.cos(a)*s,r*np.sin(a)*s) for r in (12,24,40,65,100,160,240,360,500) for a in np.deg2rad(np.arange(0,360,20))]
        options=[]
        for dx,dy in offsets:
            x=int(np.clip(desired[0]+dx,20*s,w-width-20*s));y=int(np.clip(desired[1]+dy,.19*h,.84*h-height))
            box=(x,y,x+width,y+height)
            if obstacle[y:y+height,x:x+width].any():continue
            if any(x<b[2]+8*s and x+width>b[0]-8*s and y<b[3]+8*s and y+height>b[1]-8*s for b in occupied):continue
            options.append((float((x-desired[0])**2+(y-desired[1])**2),box))
        if not options:raise RuntimeError('No clear label position during close-up.')
        return min(options,key=lambda item:item[0])[1]

    def annotate(self,source,state,ca_display,distance,preset):
        blend=self._blend
        if blend==0:return super().annotate(source,state,ca_display,distance,preset)
        # Parent frame updated the reusable ribbon RGBA array and actor matrices.
        # Fade only the context, keeping highlighted atoms and markers opaque.
        for i,(tube,mesh) in enumerate(self.tubes):
            # VTK can retain depth occlusion from RGBA-zero surfaces. Remove
            # the ribbon actors from visibility once their fade is complete.
            self.actors[i].visibility=bool(blend<1)
            self.rgb[i][:,3]=np.round(self.rgb[i][:,3].astype(float)*(1-blend)).astype(np.uint8)
            self.meshes[i].point_data['rgba']=self.rgb[i];self.meshes[i].Modified()
            tube.user_matrix=self.actors[i].user_matrix;tube.visibility=True
            rgba=self.tube_rgba[i].copy();rgba[:,3]=np.round(rgba[:,3].astype(float)*blend).astype(np.uint8)
            mesh.point_data['rgba']=rgba;mesh.Modified()
            self.ca_actors[i].prop.specular=.5-.05*blend
        self.plotter.reset_camera_clipping_range()
        self.plotter.render();source=self.plotter.screenshot(return_img=True)
        w,h=self.resolution;s=h/1080;cfg=self.cfg
        image=Image.fromarray(source[:,:,:3]);draw=ImageDraw.Draw(image)
        draw.rectangle((0,0,w,int(np.ceil(.17*h))+1),fill=cfg.background)
        draw.rectangle((0,int(np.floor(.87*h))-1,w,h),fill=cfg.background)
        draw.text((40*s,20*s),self.data.get('heading','PNPT1 structural comparison'),font=font(cfg.title_size*s),fill='white')
        draw.text((40*s,84*s),self.data.get('alignment_caption','Local backbone superposition'),font=font(26*s),fill='#CAD4DF')
        if state['phase']==5:
            draw.text((40*s,951*s),self.data.get('final_annotation','Corresponding positions in a conserved protein backbone'),font=font(39*s),fill='white')
        draw.text((40*s,1032*s),self.data.get('model_footer','AlphaFold-predicted wild-type structures | Local backbone alignment'),font=font(self.data.get('footer_font_size',27)*s),fill='#CAD4DF')
        protect=self.protect_atoms();occupied=[];max_overlap=0
        for i,(point,label,color,offset) in enumerate(zip([self.project(v) for v in ca_display],
                self.data.get('residue_labels',('Human V642','C. elegans E615')),cfg.highlight_colors,((-285,-100),(65,65)))):
            size=cfg.residue_label_size+(52-cfg.residue_label_size)*blend;f=font(size*s)
            bb=draw.textbbox((0,0),label,font=f);width=int(bb[2]-bb[0]+(22+4*blend)*s);height=int((56+14*blend)*s)
            old=np.array([np.clip(point[0]+offset[0]*s,20*s,w-width-20*s),np.clip(point[1]+offset[1]*s,.19*h,.84*h-height)])
            target=np.array(self.final_boxes[i]['box'][:2])*s
            desired=(1-blend)*old+blend*target
            box=self.clear_box(desired,width,height,protect,occupied);occupied.append(box)
            overlap=int(protect[box[1]:box[3],box[0]:box[2]].sum());max_overlap=max(max_overlap,overlap)
            edge=(float(np.clip(point[0],box[0],box[2])),float(np.clip(point[1],box[1],box[3])))
            draw.line([tuple(point),edge],fill=color,width=max(1,round(2*s)))
            if self.data.get('opaque_label_backgrounds',True):
                draw.rounded_rectangle(box,radius=6*s,fill=cfg.background)
            draw.text((box[0]+(10+2*blend)*s,box[1]+3*s),label,font=f,fill=color)
            if self.data.get('draw_ca_rings',True):
                old_radius=(5 if i==0 else 8)*s
                new_radius=cfg.ca_radius*h*.70/(2*self.plotter.camera.parallel_scale)+2*s
                radius=old_radius*(1-blend)+new_radius*blend
                draw.ellipse((point[0]-radius,point[1]-radius,point[0]+radius,point[1]+radius),outline=cfg.background,width=max(1,round(5*s*blend)))
                draw.ellipse((point[0]-radius,point[1]-radius,point[0]+radius,point[1]+radius),outline=color,width=max(1,round(2*s)))
                if i==1 and blend>.01:
                    radius-=5*s*blend
                    draw.ellipse((point[0]-radius,point[1]-radius,point[0]+radius,point[1]+radius),outline=color,width=max(1,round(2*s*blend)))
        self.label_checks.append(dict(time=state['time'],maximum_overlap_pixels=max_overlap,blend=blend))
        return np.array(image)


def snapshot():
    RECORD.mkdir(parents=True,exist_ok=True)
    path=RECORD/'preserved_files.json'
    if path.exists():return
    files=[p for root in ('output','structures') for p in Path(root).rglob('*') if p.is_file() and RECORD not in p.parents]
    files+=list(Path('.').glob('*.ipynb'))+[Path('README.md'),Path('requirements.txt')]
    write_json(path,{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})


def preserve_check():
    original=json.loads((RECORD/'preserved_files.json').read_text())
    from src.preservation import verify_manifest
    return verify_manifest(original)


def render_option_c_preview():
    snapshot();cfg,selection=selected_configuration();data=load_local_scene_data();geometry=reusable_geometry(data,cfg)
    path=Path('output/movies')/cfg.preview_filename
    if path.exists():raise FileExistsError(f'Preserving existing movie: {path}')
    scene=OptionCScene(data,geometry,cfg,resolution=cfg.preview_resolution)
    frames=round(cfg.duration*cfg.preview_fps);hold=None;start=time.perf_counter()
    try:
        with imageio.get_writer(path,format='FFMPEG',fps=cfg.preview_fps,codec='libx264',pixelformat='yuv420p',macro_block_size=1,
                   ffmpeg_log_level='error',output_params=['-crf','20','-preset','medium','-movflags','+faststart','-an']) as writer:
            for i in tqdm(range(frames),desc='Option C preview',mininterval=1.):
                frame=scene.frame(i/cfg.preview_fps);writer.append_data(frame)
                if i>=round(17*cfg.preview_fps):
                    if hold is None:hold=frame.copy()
                    else:assert np.array_equal(frame,hold)
        seconds=time.perf_counter()-start
        pd.DataFrame(scene.history).to_csv(RECORD/'frame_measurements.csv',index=False)
        pd.DataFrame(scene.label_checks).to_csv(RECORD/'label_clearance.csv',index=False)
    finally:scene.close()
    high=OptionCScene(data,geometry,cfg,resolution=cfg.resolution)
    try:
        png=Path('output/previews/PNPT1_V642_E615_presentation_C_final_frame.png')
        if png.exists():raise FileExistsError(f'Preserving existing PNG: {png}')
        Image.fromarray(high.frame(cfg.duration)).save(png)
    finally:high.close()
    validation=validate_movie(path,tuple(cfg.preview_resolution),cfg.preview_fps,cfg.duration)
    reader=imageio.get_reader(path)
    try:
        count=reader.count_frames();assert count==330
        for i in (0,195,225,255,329):assert reader.get_data(i).shape==(540,960,3)
    finally:reader.close()
    raw=path.read_bytes()
    probe=subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-i',str(path)],capture_output=True,text=True)
    assert 'Audio:' not in probe.stderr
    validation.update(actual_frames=count,hold_seconds=5,hold_frames=75,no_audio=True,
        fast_start=0<=raw.find(b'moov')<raw.find(b'mdat'),render_seconds=seconds,
        chosen_style='C: thin backbone tubes, 35% opacity',camera_view=selection['view'],
        preserved_previous_files=preserve_check(),modified_interval_seconds=[13,22])
    write_json(path.with_suffix('.validation.json'),validation)
    write_json(RECORD/'configuration.json',asdict(cfg))
    write_json(RECORD/'status.json',dict(status='Option C low-resolution preview complete; awaiting final movie approval',
        final_movie_rendered=False,preview=validation,final_frame=str(png)))
    return validation
