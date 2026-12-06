"""22-second general-audience movie using one saved, fixed structural fit.

The caller selects a validated global or local matrix and supplies it under
both scene fit keys for renderer compatibility. No fitting, alignment-method
interpolation, or individual-atom morphing occurs during the movie.
"""
from dataclasses import dataclass,asdict
from pathlib import Path
import json,time,hashlib
import numpy as np
import pandas as pd
from PIL import Image,ImageDraw
import imageio.v2 as imageio
import imageio_ffmpeg
import subprocess
from tqdm.auto import tqdm
from src.refined_animation import PresentationConfig,PresentationScene,RigidTimeline,reusable_geometry
from src.rendering import font
from src.structure_utils import load_protein,write_json
from src.final_validation import load_fit
from src.animation import smooth,validate_movie

RECORD=Path('output/analysis/simplified_presentation')


@dataclass
class SimpleConfig(PresentationConfig):
    phases: tuple = (5.,4.,4.,4.,5.)
    close_magnification: float = 1.18
    global_close_scale: float = 12.*.68*(.70/.63)/1.18
    initial_size_gain: float = 1.20
    residue_label_size: int = 42
    protein_label_size: int = 44
    preview_filename: str = 'PNPT1_V642_E615_presentation_preview.mp4'
    final_filename: str = 'PNPT1_V642_E615_presentation.mp4'
    title_size: int = 48

    def __post_init__(self):
        if len(self.phases)!=5 or min(self.phases)<=0:raise ValueError('Five positive phase durations required.')
        if not 0<self.stop_ramp<=self.phases[3]/2:raise ValueError('Stop ramp must fit the close-up phase.')
        if not 0<self.opaque_radius<self.hidden_radius:raise ValueError('Invalid context radii.')


def simple_angle(t,cfg):
    a,b,c,d,e=np.cumsum(cfg.phases);t=float(np.clip(t,0,d));v=cfg.rotation_speed
    if t<=c:return v*t
    # Smoothly reduce speed to 50% in the first second of close-up, then
    # decelerate to zero in its final second. Hold starts exactly at 17 s.
    ramp=cfg.stop_ramp;fraction=cfg.close_rotation_fraction
    u=min(1,(t-c)/ramp)
    angle=v*c+v*ramp*(u-(1-fraction)*(u**3-.5*u**4))
    if t<=c+ramp:return angle
    speed=v*fraction;stop=d-ramp
    if t<=stop:return angle+speed*(t-c-ramp)
    u=(t-stop)/ramp
    return angle+speed*(stop-c-ramp)+speed*ramp*(u-u**3+.5*u**4)


class SimpleTimeline:
    ca_points=RigidTimeline.ca_points

    def __init__(self,data,cfg):
        self.cfg=cfg;self.data=data;self.fit_matrix=data['fits']['local']['matrix']

    def state(self,t):
        cfg=self.cfg;a,b,c,d,e=np.cumsum(cfg.phases);t=float(np.clip(t,0,e))
        zoom=smooth((t-c)/(d-c))
        return dict(time=t,alignment=self.fit_matrix.copy(),local_blend=1.,
            spread=1-smooth((t-a)/(b-a)),highlight=smooth((t-b)/min(2.,c-b)),
            camera_focus=zoom,zoom_global=zoom,zoom_local=0.,context_fade=zoom,
            angle=simple_angle(t,cfg),view_adjustment=smooth((t-b)/(c-b)),
            phase=int(np.searchsorted([a,b,c,d],t,side='right'))+1)


def load_local_scene_data():
    local=load_fit('local_10_guard2_N_CA_C_sequence')
    return dict(proteins=[load_protein(a) for a in ('Q8TCS8','Q965N3')],fits={'local':local,'global':local})


class SimpleScene(PresentationScene):
    def __init__(self,data,geometry,cfg=None,resolution=None):
        cfg=cfg or SimpleConfig()
        # Existing mesh, actor, PCA-camera, lighting and point-alpha infrastructure.
        super().__init__(data,geometry,cfg,resolution)
        self.timeline=SimpleTimeline(data,cfg)
        self.plotter.renderer.SetViewport(0,.13,1,.83)
        h,w=data['proteins'];m=data['fits']['local']['matrix']
        aligned=np.vstack([h['ca'],w['ca']@m[:3,:3].T+m[:3,3]])
        oriented=aligned@self.initial_view.T
        self.center=((oriented.min(0)+oriented.max(0))/2)@self.initial_view
        oldscale=self.data.get('overview_reference_scale')
        if oldscale is None:
            oldscale=float(pd.read_csv('output/analysis/presentation_v2/preview_frame_measurements.csv').iloc[0].camera_scale)
        self.requested_overview=oldscale*(.70/.63)/cfg.initial_size_gain/data.get('overview_magnification_gain',1.)
        self.detailed_overview_scale=oldscale
        self.framing=[]
        self.backend['alignment']=self.data.get('alignment_backend','Saved local backbone transform, fixed for every frame')
        self.backend['view_correction_timing']='Shared viewing adjustment during site identification (9-13 s), complete before close-up'

    def nominal_view(self,t):
        from scipy.spatial.transform import Rotation
        return Rotation.from_rotvec(np.array([0,1,0])*np.deg2rad(simple_angle(t,self.cfg))).as_matrix()@self.initial_view

    def frame(self,t,preset=None,shared_view=None):
        state=self.timeline.state(t)
        # Increase screen prominence ~20% through a taller viewport and modest
        # camera gain. Safely back off when a complete oriented monomer
        # needs more space. This is camera framing, not a structural fit.
        q=self.view_correction([state['view_adjustment']]).as_matrix()[0]@self.nominal_view(t)
        points=[]
        for i,p in enumerate(self.data['proteins']):
            m=np.eye(4) if i==0 else state['alignment']
            xyz=p['ca']@m[:3,:3].T+m[:3,3]
            xyz=(xyz-self.center)@q.T
            xyz[:,0]+=(-.5 if i==0 else .5)*self.separation*state['spread']
            points.append(xyz)
        points=np.vstack(points);aspect=self.resolution[0]/(self.resolution[1]*.70)
        safe=max((np.max(np.abs(points[:,1]))+2.2)/.98,
                 (np.max(np.abs(points[:,0]))+2.2)/(aspect*.95))
        self.overview_scale=max(self.requested_overview,float(safe))
        self.framing.append(dict(time=float(t),requested_scale=self.requested_overview,safe_scale=safe,
                                 used_overview_scale=self.overview_scale))
        return super().frame(t,preset,shared_view)

    def annotate(self,source,state,ca_display,distance,preset):
        cfg=self.cfg;w,h=self.resolution;s=h/1080
        image=Image.fromarray(source[:,:,:3]);draw=ImageDraw.Draw(image)
        draw.rectangle((0,0,w,int(np.ceil(.17*h))+1),fill=cfg.background)
        draw.rectangle((0,int(np.floor(.87*h))-1,w,h),fill=cfg.background)
        def text(x,y,label,size,color='white',italic=False):
            draw.text((int(x*s),int(y*s)),label,font=font(size*s,italic),fill=color)
        text(40,20,self.data.get('heading','PNPT1 structural comparison'),cfg.title_size)
        text(40,84,self.data.get('alignment_caption','Local backbone superposition'),26,'#CAD4DF')
        progress=1-state['spread']
        label_colors=self.data.get('protein_label_colors',('#74B3FF','#FFB36A'))
        if state['phase']<=3:
            for i,name in enumerate(self.data.get('names',('Human PNPT1','C. elegans PNPT-1'))):
                x=(270 if i==0 else 1130)*(1-progress)+(40 if i==0 else 390)*progress
                text(x,128,name,cfg.protein_label_size-(cfg.protein_label_size-32)*progress,
                     label_colors[i],i==1)
            if self.data.get('variant_lines'):
                for i,lines in enumerate(self.data['variant_lines']):
                    for j,line in enumerate(lines):
                        text(40 if i==0 else 1080,945+36*j,line,28,label_colors[i])
        if state['highlight']>0:
            boxes=[]
            for i,(point,label,color,offset) in enumerate(zip([self.project(v) for v in ca_display],
                    self.data.get('residue_labels',('Human V642','C. elegans E615')),cfg.highlight_colors,((-285,-100),(65,65)))):
                f=font(cfg.residue_label_size*s);bb=draw.textbbox((0,0),label,font=f)
                width=bb[2]-bb[0]+22*s;height=56*s
                x=float(np.clip(point[0]+offset[0]*s,20*s,w-width-20*s))
                y=float(np.clip(point[1]+offset[1]*s,.19*h,.84*h-height))
                if boxes and x<boxes[0][2] and x+width>boxes[0][0] and y<boxes[0][3] and y+height>boxes[0][1]:
                    y=min(.84*h-height,y+75*s)
                box=(x,y,x+width,y+height);boxes.append(box)
                nearest=(float(np.clip(point[0],x,x+width)),float(np.clip(point[1],y,y+height)))
                draw.line([tuple(point),nearest],fill=color,width=max(1,round(2*s)))
                if self.data.get('opaque_label_backgrounds',True):
                    draw.rounded_rectangle(box,radius=6*s,fill=cfg.background)
                draw.text((x+10*s,y+3*s),label,font=f,fill=color)
                if self.data.get('draw_ca_rings',True):
                    radius=(5 if i==0 else 8)*s
                    draw.ellipse((point[0]-radius,point[1]-radius,point[0]+radius,point[1]+radius),outline=color,width=max(1,round(2*s)))
        if state['phase']==5:
            text(40,951,self.data.get('final_annotation','Corresponding positions in a conserved protein backbone'),39)
        text(40,1032,self.data.get('model_footer','AlphaFold-predicted wild-type structures | Local backbone alignment'),self.data.get('footer_font_size',27),'#CAD4DF')
        return np.array(image)


def save_previous_manifest():
    RECORD.mkdir(parents=True,exist_ok=True)
    path=RECORD/'preserved_existing_files.json'
    if not path.exists():
        paths=[p for root in ('output','structures') for p in Path(root).rglob('*') if p.is_file() and RECORD not in p.parents]
        paths+=[Path(p) for p in ('protein_variant_visualization.ipynb','README.md','requirements.txt')]
        write_json(path,{p.as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})


def check_previous_manifest():
    original=json.loads((RECORD/'preserved_existing_files.json').read_text())
    from src.preservation import verify_manifest
    return verify_manifest(original)


def render_simple(cfg=None,preview=True):
    cfg=cfg or SimpleConfig()
    if not preview and not cfg.final_approved:raise PermissionError('Simplified preview approval is required before final export.')
    save_previous_manifest()
    data=load_local_scene_data();geometry=reusable_geometry(data,cfg)
    resolution=cfg.preview_resolution if preview else cfg.resolution;fps=cfg.preview_fps if preview else cfg.fps
    path=Path('output/movies')/(cfg.preview_filename if preview else cfg.final_filename)
    if path.exists():raise FileExistsError(f'Preserving existing file: {path}')
    scene=SimpleScene(data,geometry,cfg,resolution);frames=round(cfg.duration*fps);hold=None;start=time.perf_counter()
    try:
        with imageio.get_writer(path,format='FFMPEG',fps=fps,codec='libx264',pixelformat='yuv420p',macro_block_size=1,
                    ffmpeg_log_level='error',output_params=['-crf','20' if preview else '17','-preset','medium','-movflags','+faststart','-an']) as writer:
            for i in tqdm(range(frames),desc='Simplified preview' if preview else 'Simplified final',mininterval=1.):
                frame=scene.frame(i/fps);writer.append_data(frame)
                if i>=round(sum(cfg.phases[:4])*fps):
                    if hold is None:hold=frame.copy()
                    else:assert np.array_equal(hold,frame),'Final hold changed.'
        seconds=time.perf_counter()-start
        pd.DataFrame(scene.history).to_csv(RECORD/('preview_frames.csv' if preview else 'final_frames.csv'),index=False)
        pd.DataFrame(scene.framing).to_csv(RECORD/('preview_framing.csv' if preview else 'final_framing.csv'),index=False)
        backend=scene.backend
    finally:scene.close()
    # Full-resolution still is a static preview, not an unapproved final movie.
    high=SimpleScene(data,geometry,cfg,resolution=cfg.resolution)
    try:
        last=high.frame(cfg.duration)
        final_png=Path('output/previews/PNPT1_V642_E615_presentation_final_frame.png')
        if final_png.exists():
            assert np.array_equal(last,np.array(Image.open(final_png))), 'Existing final PNG differs; choose a new output name.'
        else:Image.fromarray(last).save(final_png)
    finally:high.close()
    validation=validate_movie(path,tuple(resolution),fps,cfg.duration)
    reader=imageio.get_reader(path)
    try:
        count=reader.count_frames();assert count==frames
        for index in (0,round(9*fps),round(13*fps),round(17*fps),frames-1):
            assert reader.get_data(index).shape==(resolution[1],resolution[0],3)
    finally:reader.close()
    raw=path.read_bytes()
    probe=subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-i',str(path)],capture_output=True,text=True)
    assert 'Audio:' not in probe.stderr
    validation.update(actual_frames=count,final_hold_seconds=cfg.phases[-1],final_hold_frames=round(cfg.phases[-1]*fps),
        no_audio=True,fast_start=0<=raw.find(b'moov')<raw.find(b'mdat'),render_seconds=seconds,
        saved_local_transform_used_throughout=True,preserved_prior_files=check_previous_manifest(),backend=backend)
    write_json(path.with_suffix('.validation.json'),validation)
    write_json(RECORD/'configuration.json',asdict(cfg))
    write_json(RECORD/'preview_status.json',dict(status='Simplified preview complete; awaiting approval before final movie',
        final_movie_rendered=not preview,validation=validation,final_still=str(final_png)))
    return validation
