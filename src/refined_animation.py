"""Presentation v2: continuous global-to-local rigid alignment, reusable meshes.

Alignment matrices use column vectors. A shared display rotation is applied after
the alignment transform. Only alpha scalars, actor matrices, camera and text vary
per frame; neither atomic coordinates nor molecular meshes are morphed.
"""
from dataclasses import dataclass,asdict
from pathlib import Path
import time
import numpy as np
import pandas as pd
import pyvista as pv
from scipy.spatial.transform import Rotation,Slerp
from PIL import Image,ImageDraw
import imageio.v2 as imageio
from tqdm.auto import tqdm
from src.config import Config
from src.rendering import cartoon,font,unit
from src.equivalence_figures import atom_mesh
from src.animation import smooth,validate_movie
from src.structure_utils import write_json
from src.final_validation import OUTPUT,verify_results_preserved


@dataclass
class PresentationConfig:
    phases: tuple = (7.,5.,5.,5.,5.,3.)
    rotation_speed: float = 12.
    close_rotation_fraction: float = .5
    stop_ramp: float = 1.
    neighborhood_radius: float = 12.
    opaque_radius: float = 8.
    hidden_radius: float = 15.
    distant_opacity: float = 0.
    global_close_scale: float = 12.
    close_magnification: float = 1.
    ca_radius: float = .34
    atom_radius: float = .23
    stick_radius: float = .095
    title_size: int = 46
    measurement_size: int = 48
    residue_label_size: int = 38
    metric_size: int = 32
    protein_colors: tuple = ('#387FD9','#E58B35')
    highlight_colors: tuple = ('#26E6FF','#F3E329')
    background: str = '#101820'
    resolution: tuple = (1920,1080)
    fps: int = 30
    preview_resolution: tuple = (960,540)
    preview_fps: int = 15
    preview_filename: str = 'PNPT1_V642_E615_structural_comparison_v2_preview.mp4'
    final_filename: str = 'PNPT1_V642_E615_structural_comparison_v2.mp4'
    final_approved: bool = False

    @property
    def duration(self):return float(sum(self.phases))

    def __post_init__(self):
        if len(self.phases)!=6 or min(self.phases)<=0:raise ValueError('Six positive phase durations required.')
        if not 0<self.stop_ramp<=self.phases[4]:raise ValueError('Stop ramp must fit phase 5.')
        if not 0<self.opaque_radius<self.hidden_radius:raise ValueError('Opaque radius must be smaller than hide radius.')
        if not 0<=self.distant_opacity<=1:raise ValueError('Distant opacity must be in [0,1].')


def spin_angle(t,cfg):
    a,b,c,d,e,f=np.cumsum(cfg.phases);t=float(np.clip(t,0,e))
    speed=cfg.rotation_speed;fraction=cfg.close_rotation_fraction
    if t<=c:return speed*t
    u=min(1,(t-c)/(d-c))
    # Integral of 1-(1-fraction)*smoothstep(u).
    angle=speed*c+speed*(d-c)*(u-(1-fraction)*(u**3-.5*u**4))
    if t<=d:return angle
    speed*=fraction
    stop=e-cfg.stop_ramp
    if t<=stop:return angle+speed*(t-d)
    u=(t-stop)/cfg.stop_ramp
    return angle+speed*(stop-d)+speed*cfg.stop_ramp*(u-u**3+.5*u**4)


class RigidTimeline:
    def __init__(self,data,cfg=None):
        self.data=data;self.cfg=cfg or PresentationConfig()
        self.global_matrix=data['fits']['global']['matrix']
        self.local_matrix=data['fits']['local']['matrix']
        self.slerp=Slerp([0,1],Rotation.from_matrix(np.array([self.global_matrix[:3,:3],self.local_matrix[:3,:3]])))

    def state(self,t):
        cfg=self.cfg;a,b,c,d,e,f=np.cumsum(cfg.phases);t=float(np.clip(t,0,f))
        blend=smooth((t-c)/(d-c))
        alignment=np.eye(4)
        alignment[:3,:3]=self.slerp([blend]).as_matrix()[0]
        alignment[:3,3]=(1-blend)*self.global_matrix[:3,3]+blend*self.local_matrix[:3,3]
        if t<=c:alignment=self.global_matrix.copy()
        if t>=d:alignment=self.local_matrix.copy()
        return dict(time=t,alignment=alignment,local_blend=blend,
            spread=1-smooth((t-a)/(b-a)),highlight=smooth((t-b)/min(2,c-b)),
            camera_focus=smooth((t-b)/(c-b)),zoom_global=smooth((t-b)/(c-b)),
            zoom_local=smooth((t-d)/(e-d)),context_fade=.95*smooth((t-b)/(c-b))+.05*smooth((t-c)/(d-c)),
            angle=spin_angle(t,cfg),view_adjustment=smooth((t-b)/(c-b)),
            phase=int(np.searchsorted([a,b,c,d,e],t,side='right'))+1)

    def ca_points(self,state):
        h,w=self.data['proteins'];m=state['alignment']
        hi,wi=self.data.get('site',(641,614))
        return np.array([h['ca'][hi],(m@np.r_[w['ca'][wi],1])[:3]])


def reusable_geometry(data,cfg):
    base=data.get('cartoon_config',Config())
    return dict(cartoons=[cartoon(p,base)[0] for p in data['proteins']],
                highlights=[atom_mesh(p['residues'][i],cfg) for p,i in zip(data['proteins'],data.get('site',(641,614)))])


class PresentationScene:
    def __init__(self,data,geometry,cfg=None,resolution=None):
        self.cfg=cfg or PresentationConfig();self.data=data;self.timeline=RigidTimeline(data,self.cfg)
        self.resolution=tuple(resolution or self.cfg.resolution);cfg=self.cfg
        self.plotter=pv.Plotter(off_screen=True,window_size=self.resolution,lighting='three lights')
        p=self.plotter;p.set_background(cfg.background);p.enable_parallel_projection()
        p.enable_anti_aliasing('msaa',multi_samples=4);p.enable_depth_peeling(number_of_peels=8,occlusion_ratio=0)
        p.renderer.SetViewport(0,.17,1,.80)
        self.meshes=[];self.actors=[];self.highlights=[];self.ca_actors=[];self.rgb=[]
        for i in range(2):
            mesh=geometry['cartoons'][i].copy();color=np.array(pv.Color(cfg.protein_colors[i]).int_rgb,dtype=np.uint8)
            rgba=np.empty((mesh.n_points,4),dtype=np.uint8);rgba[:,:3]=color;rgba[:,3]=255
            mesh['rgba']=rgba;self.rgb.append(rgba)
            self.meshes.append(mesh)
            self.actors.append(p.add_mesh(mesh,scalars='rgba',rgb=True,smooth_shading=True,ambient=.38,specular=.25))
            atoms,ca=geometry['highlights'][i]
            self.highlights.append(p.add_mesh(atoms,color=cfg.highlight_colors[i],smooth_shading=True,ambient=.45,specular=.4))
            self.ca_actors.append(p.add_mesh(ca,color=cfg.highlight_colors[i],smooth_shading=True,ambient=.45,specular=.5))
        h,w=data['proteins'];g=data['fits']['global']['matrix']
        all_ca=np.vstack([h['ca'],w['ca']@g[:3,:3].T+g[:3,3]])
        self.center=(all_ca.min(0)+all_ca.max(0))/2
        core=h['ca'][h['plddt']>=70];_,_,vt=np.linalg.svd(core-core.mean(0))
        basis=vt[[1,0,2]].T
        if np.linalg.det(basis)<0:basis[:,2]*=-1
        self.initial_view=basis.T
        coords=(all_ca-self.center)@basis
        radius=float(np.max(np.linalg.norm(coords,axis=1)))
        self.separation=float(np.ptp(coords[:,0])+15)
        aspect=self.resolution[0]/(self.resolution[1]*.63)
        self.overview_scale=max(np.ptp(coords[:,1])*.56,(self.separation+2*radius)/aspect*.55)
        # Informative local view: normal to the local backbone PCA plane. Select
        # front/back and roll signs minimizing the additional shared view rotation.
        hi=data.get('site',(641,614))[0]
        local=h['ca'][max(0,hi-10):hi+11];_,_,axes=np.linalg.svd(local-local.mean(0))
        nominal=self.nominal_view(sum(cfg.phases[:5]))
        choices=[]
        for sign_z in (-1,1):
            for sign_up in (-1,1):
                direction=axes[2]*sign_z;up=axes[1]*sign_up
                right=unit(np.cross(up,direction));up=unit(np.cross(direction,right))
                view=np.stack([right,up,direction]);angle=Rotation.from_matrix(view@nominal.T).magnitude()
                choices.append((angle,view))
        correction_angle,self.final_view=min(choices,key=lambda item:item[0])
        self.view_correction=Slerp([0,1],Rotation.from_matrix(np.array([np.eye(3),self.final_view@nominal.T])))
        self.history=[]
        p.show(auto_close=False,interactive=False)
        self.backend=dict(window=p.render_window.GetClassName(),capabilities=p.render_window.ReportCapabilities().split('OpenGL extensions:')[0].strip(),
                          off_screen=True,antialiasing='MSAA 4x',view_correction_degrees=float(np.rad2deg(correction_angle)),
                          view_correction_timing='Shared camera-equivalent rotation during global localization; complete before local interpolation')

    def nominal_view(self,t):
        return Rotation.from_rotvec(np.array([0,1,0])*np.deg2rad(spin_angle(t,self.cfg))).as_matrix()@self.initial_view

    def project(self,point):
        r=self.plotter.renderer;r.SetWorldPoint(*point,1);r.WorldToDisplay();x,y,z=r.GetDisplayPoint()
        return np.array([x,self.resolution[1]-y])

    def frame(self,t,preset=None,shared_view=None):
        state=self.timeline.state(t);cfg=self.cfg;h,w=self.data['proteins']
        if preset:
            is_local=preset=='local_close'
            state.update(alignment=self.timeline.local_matrix.copy() if is_local else self.timeline.global_matrix.copy(),
                local_blend=float(is_local),spread=0.,highlight=1.,camera_focus=0. if preset=='global_full' else 1.,
                zoom_global=0. if preset=='global_full' else 1.,zoom_local=0. if preset=='global_full' else 1.,
                context_fade=0. if preset=='global_full' else 1.,phase=6 if is_local else 3)
        q=self.view_correction([state['view_adjustment']]).as_matrix()[0]@self.nominal_view(t)
        if shared_view is not None:q=shared_view
        ca_ref=self.timeline.ca_points(state);midpoint=ca_ref.mean(0)
        world_matrices=[];ca_display=[]
        for i in range(2):
            alignment=np.eye(4) if i==0 else state['alignment']
            matrix=np.eye(4);matrix[:3,:3]=q@alignment[:3,:3]
            matrix[:3,3]=q@(alignment[:3,3]-self.center)+np.array([(-.5 if i==0 else .5)*self.separation*state['spread'],0,0])
            world_matrices.append(matrix)
            self.actors[i].user_matrix=matrix
            for actor in (self.highlights[i],self.ca_actors[i]):
                actor.user_matrix=matrix;actor.visibility=bool(state['highlight']>0);actor.prop.opacity=state['highlight']
            # Radial visibility is defined in the alignment reference frame, before
            # shared viewing rotation. Actor geometry is never reconstructed.
            native=self.meshes[i].points
            aligned=native@alignment[:3,:3].T+alignment[:3,3]
            distance=np.linalg.norm(aligned-midpoint,axis=1)
            u=np.clip((distance-cfg.opaque_radius)/(cfg.hidden_radius-cfg.opaque_radius),0,1)
            local_alpha=1-(1-cfg.distant_opacity)*(u*u*(3-2*u))
            local_alpha[distance>=cfg.hidden_radius]=cfg.distant_opacity
            alpha=1-state['context_fade']*(1-local_alpha)
            self.rgb[i][:,3]=np.round(alpha*255).astype(np.uint8)
            self.meshes[i].point_data['rgba']=self.rgb[i]
            self.meshes[i].Modified()
            point=(matrix@np.r_[self.data['proteins'][i]['ca'][self.data.get('site',(641,614))[i]],1])[:3]
            ca_display.append(point)
        focus=state['camera_focus']*(q@(midpoint-self.center))
        final_scale=cfg.neighborhood_radius*.68/cfg.close_magnification
        scale=self.overview_scale*(1-state['zoom_global'])+cfg.global_close_scale*state['zoom_global']
        scale=scale*(1-state['zoom_local'])+final_scale*state['zoom_local']
        p=self.plotter;p.camera.position=focus+np.array([0,0,450]);p.camera.focal_point=focus
        p.camera.up=(0,1,0);p.camera.parallel_scale=float(scale);p.reset_camera_clipping_range();p.render()
        image=p.screenshot(return_img=True)
        actual=float(np.linalg.norm(ca_ref[0]-ca_ref[1]))
        assert np.isclose(actual,np.linalg.norm(ca_display[0]-ca_display[1]),atol=1e-8) or state['spread']>0
        result=self.annotate(image,state,ca_display,actual,preset)
        self.history.append(dict(time=float(t),phase=state['phase'],local_blend=state['local_blend'],CA_separation_A=actual,
                    worm_rotation_determinant=float(np.linalg.det(state['alignment'][:3,:3])),
                    worm_rotation_orthogonality_error=float(np.max(np.abs(state['alignment'][:3,:3].T@state['alignment'][:3,:3]-np.eye(3)))),
                    context_fade=state['context_fade'],camera_scale=float(scale),spin_angle=state['angle']))
        return result

    def annotate(self,source,state,ca_display,distance,preset):
        cfg=self.cfg;w,h=self.resolution;s=h/1080
        image=Image.fromarray(source[:,:,:3]);draw=ImageDraw.Draw(image)
        draw.rectangle((0,0,w,int(h*.20)-1),fill=cfg.background);draw.rectangle((0,int(h*.83),w,h),fill=cfg.background)
        def text(x,y,value,size=32,color='white',italic=False):
            draw.text((int(x*s),int(y*s)),value,font=font(size*s,italic),fill=color)
        phase=state['phase'];glob=self.data['fits']['global']['fit'];local=self.data['fits']['local']['fit']
        if phase==1:title=self.data.get('heading','Human and worm PNPT1')
        elif phase<=3:title='Global structural alignment'
        else:title='Local backbone superposition'
        text(40,20,title,cfg.title_size)
        if phase==1:
            text(40,88,'Broadly conserved protein architecture',cfg.metric_size)
        elif phase<=3:
            text(40,88,f"Core RMSD: {glob['rmsd_A']:.2f} Å | {glob['fitted_residues']} fitted residues",cfg.metric_size)
        elif phase==4:
            text(40,88,'Transition from global to local alignment',cfg.metric_size)
        else:
            text(40,88,f"Local backbone RMSD: {local['rmsd_A']:.2f} Å",cfg.metric_size)
            text(40,137,f"{local['fitted_residues']} fitted residues | {local['fitted_atoms']} backbone atoms",29)
        if phase<=4:
            progress=1-state['spread']
            for i,name in enumerate(self.data.get('names',('Human PNPT1','C. elegans PNPT-1'))):
                xx=(270 if i==0 else 1150)*(1-progress)+(40 if i==0 else 345)*progress
                text(xx,142,name,36-7*progress,cfg.protein_colors[i],i==1)
        if state['highlight']>0:
            text(1215,72,f'Cα separation: {distance:.2f} Å',cfg.measurement_size)
            projected=[self.project(point) for point in ca_display]
            # Dashes are projected from actual transformed atom endpoints; value is
            # computed in 3D. Never offset the atoms to make them distinguishable.
            a,b=projected;length=np.linalg.norm(b-a);steps=max(1,int(length/(11*s)))
            for k in range(steps):
                aa=a+(b-a)*k/steps;bb=a+(b-a)*min(1,(k+.6)/steps)
                draw.line([tuple(aa),tuple(bb)],fill='white',width=max(1,round(3*s)))
            boxes=[]
            for i,(point,label,color,offset) in enumerate(zip(projected,self.data.get('residue_labels',('Human V642','C. elegans E615')),cfg.highlight_colors,((-270,-100),(65,65)))):
                f=font(cfg.residue_label_size*s);bbox=draw.textbbox((0,0),label,font=f);width=bbox[2]-bbox[0]+22*s;height=52*s
                x=float(np.clip(point[0]+offset[0]*s,20*s,w-width-20*s));y=float(np.clip(point[1]+offset[1]*s,.22*h,.78*h-height))
                if boxes and x<boxes[0][2] and x+width>boxes[0][0] and y<boxes[0][3] and y+height>boxes[0][1]:y=min(.78*h-height,y+70*s)
                box=(x,y,x+width,y+height);boxes.append(box)
                nearest=np.array([np.clip(point[0],x,x+width),np.clip(point[1],y,y+height)])
                draw.line([tuple(point),tuple(nearest)],fill=color,width=max(1,round(2*s)))
                draw.rounded_rectangle(box,radius=6*s,fill=cfg.background)
                draw.text((x+10*s,y+3*s),label,font=f,fill=color)
                radius=(5 if i==0 else 8)*s
                draw.ellipse((point[0]-radius,point[1]-radius,point[0]+radius,point[1]+radius),outline=color,width=max(1,round(2*s)))
        if phase==6:
            text(40,915,'Corresponding positions in a conserved local protein backbone',37)
        elif phase==5:
            text(40,915,'Corresponding backbone positions',37)
        elif phase==4:
            text(40,915,'Same proteins, rigid-body local superposition',35)
        elif phase==3:
            text(40,915,'Candidate deletion sites after global alignment',35)
        if phase>=4:text(40,977,'Target residues and neighbors excluded from local fitting',29)
        text(40,1032,'Wild-type AlphaFold predictions',27,color='#CAD4DF')
        return np.array(image)

    def close(self):self.plotter.close()


def simplified_sequence_figure(data):
    h,w=data['proteins'];table=pd.read_csv('output/analysis/equivalence_v2/sequence_correspondence.csv')
    local=table.loc[table.human_residue.between(630,654)]
    image=Image.new('RGB',(1920,1080),'#101820');draw=ImageDraw.Draw(image)
    draw.text((60,65),'Local sequence correspondence',font=font(64),fill='white')
    draw.text((60,165),'Human V642  ↔  C. elegans E615',font=font(42),fill='white')
    for k,row in enumerate(local.itertuples()):
        x=350+k*58
        for y,number,aa,color,target in [(380,row.human_residue,row.human_aa,'#26E6FF',642),(670,row.worm_residue,row.worm_aa,'#F3E329',615)]:
            if number==target:draw.rounded_rectangle((x-8,y-5,x+45,y+75),radius=5,fill=color)
            draw.text((x,y),aa,font=font(58),fill='#101820' if number==target else 'white')
            if number%5==0 or number==target:draw.text((x-8,y-65),str(number),font=font(26),fill=color if number==target else '#BCC9D6')
        draw.text((x+8,525),'|' if row.identical else '.',font=font(44),fill='white' if row.identical else '#718397')
    draw.text((60,390),'Human',font=font(43),fill='#387FD9')
    draw.text((60,680),'C. elegans',font=font(43,True),fill='#E58B35')
    draw.text((60,900),'| Identical residue       . Substitution',font=font(35),fill='#D2DDE8')
    draw.text((60,995),'Global BLOSUM62 sequence alignment | Same site correspondence in all 18 tested scoring settings',font=font(28),fill='#CAD4DF')
    path=Path('output/previews/presentation_v2_05_sequence.png');image.save(path)
    return path


def final_static_figures(data,geometry,cfg):
    scene=PresentationScene(data,geometry,cfg)
    paths=[]
    try:
        for preset,name in [('global_full','presentation_v2_01_global.png'),('global_close','presentation_v2_02_global_closeup.png'),
                            ('local_close','presentation_v2_03_local_closeup.png')]:
            view=scene.initial_view if preset=='global_full' else scene.final_view
            frame=scene.frame(cfg.duration,preset=preset,shared_view=view)
            path=Path('output/previews')/name;Image.fromarray(frame).save(path);paths.append(path)
        combined=Image.new('RGB',(3840,1080),cfg.background)
        combined.paste(Image.open(paths[1]),(0,0));combined.paste(Image.open(paths[2]),(1920,0))
        path=Path('output/previews/presentation_v2_04_global_vs_local.png');combined.save(path);paths.append(path)
        paths.append(simplified_sequence_figure(data))
        for t in (0,7,12,15,17,19.5,22,25,27,30):
            path=Path(f'output/previews/presentation_v2_t{t:04.1f}s.png')
            Image.fromarray(scene.frame(t)).save(path)
        write_json(OUTPUT/'rendering_backend.json',scene.backend)
        write_json(OUTPUT/'presentation_configuration.json',asdict(cfg))
        write_json(OUTPUT/'figure_manifest.json',[str(p) for p in paths])
    finally:scene.close()
    return paths


def render_presentation_movie(data,geometry,cfg=None,preview=True):
    cfg=cfg or PresentationConfig()
    if not preview and not cfg.final_approved:raise PermissionError('Revised preview approval required before final export.')
    resolution=cfg.preview_resolution if preview else cfg.resolution;fps=cfg.preview_fps if preview else cfg.fps
    if any(n%2 for n in resolution):raise ValueError('H.264 yuv420p requires even dimensions.')
    path=Path('output/movies')/(cfg.preview_filename if preview else cfg.final_filename)
    path.parent.mkdir(exist_ok=True,parents=True)
    scene=PresentationScene(data,geometry,cfg,resolution);frames=round(cfg.duration*fps);start=time.perf_counter()
    try:
        with imageio.get_writer(path,format='FFMPEG',fps=fps,codec='libx264',pixelformat='yuv420p',macro_block_size=1,
                    ffmpeg_log_level='error',output_params=['-crf','20' if preview else '17','-preset','medium','-movflags','+faststart','-an']) as writer:
            for i in tqdm(range(frames),desc='Revised preview' if preview else 'Revised final',mininterval=.8):
                writer.append_data(scene.frame(i/fps))
        pd.DataFrame(scene.history).to_csv(OUTPUT/('preview_frame_measurements.csv' if preview else 'final_frame_measurements.csv'),index=False)
        backend=scene.backend
    finally:scene.close()
    validation=validate_movie(path,resolution,fps,cfg.duration)
    raw=path.read_bytes();validation.update(frames=frames,fast_start=0<=raw.find(b'moov')<raw.find(b'mdat'),
        wall_time_seconds=time.perf_counter()-start,backend=backend)
    write_json(path.with_suffix('.validation.json'),validation)
    verify_results_preserved()
    write_json(OUTPUT/'presentation_status.json',dict(status='Revised low-resolution preview complete; awaiting approval for full-resolution movie',
        revised_preview_rendered=preview,revised_final_rendered=not preview,validation=validation))
    return validation
