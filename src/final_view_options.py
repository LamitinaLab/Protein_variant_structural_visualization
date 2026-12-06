"""Static-only visibility search for the simplified movie's final close-up.

The existing local matrix and native atoms are read unchanged. Camera directions
are ranked using rendered atom/CA visibility, not a new molecular superposition.
No movie exporter is called here.
"""
from dataclasses import dataclass,asdict
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
import pyvista as pv
from scipy.ndimage import binary_dilation
from PIL import Image,ImageDraw
from src.simple_presentation import SimpleConfig,SimpleScene,load_local_scene_data
from src.refined_animation import reusable_geometry
from src.rendering import unit,font
from src.structure_utils import write_json
from src.preservation import recorded_relative_path

RECORD=Path('output/analysis/final_view_options')
PREVIEWS=Path('output/previews')


@dataclass
class ViewOptions:
    resolution: tuple = (1920,1080)
    magnification_gain: float = 1.30
    opaque_radius: float = 8.
    hide_radius: float = 15.
    faded_ribbon_opacity: float = .30
    tube_opacity: float = .35
    tube_radius: float = .10
    minimal_tube_radius: float = .07
    label_size: int = 52
    label_clearance_pixels: int = 18
    azimuths: tuple = (0.,60.,120.,180.,240.,300.)
    elevations: tuple = (-45.,-15.,15.,45.)


def snapshot():
    RECORD.mkdir(parents=True,exist_ok=True)
    path=RECORD/'preserved_files.json'
    if path.exists():return
    files=[p for root in ('output','structures') for p in Path(root).rglob('*') if p.is_file() and RECORD not in p.parents]
    files += [Path(p) for p in ('protein_variant_visualization.ipynb','simplified_pnpt1_presentation.ipynb','README.md','requirements.txt')]
    write_json(path,{p.as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files})


def preservation_check():
    original=json.loads((RECORD/'preserved_files.json').read_text())
    from src.preservation import verify_manifest
    return verify_manifest(original)


def camera_matrix(baseline,azimuth,elevation):
    az,el=np.deg2rad([azimuth,elevation]);right,up,direction=baseline
    direction=unit(np.cos(el)*np.cos(az)*direction+np.cos(el)*np.sin(az)*right+np.sin(el)*up)
    right=unit(np.cross(up,direction));up=unit(np.cross(direction,right))
    return np.stack([right,up,direction])


class FinalViewRenderer:
    def __init__(self,options=None,data=None,cfg=None):
        self.options=options or ViewOptions();o=self.options;self.cfg=cfg or SimpleConfig()
        self.data=data or load_local_scene_data();self.geometry=reusable_geometry(self.data,self.cfg)
        helper=SimpleScene(self.data,self.geometry,self.cfg,resolution=o.resolution)
        self.baseline=helper.final_view.copy();helper.close()
        self.scale=self.cfg.global_close_scale/o.magnification_gain
        self.matrix=self.data['fits']['local']['matrix'].copy()
        h,w=self.data['proteins']
        hi,wi=self.data.get('site',(641,614))
        self.ca=np.array([h['ca'][hi],(self.matrix@np.r_[w['ca'][wi],1])[:3]])
        self.midpoint=self.ca.mean(0)
        self.actor_matrices=[]
        self.p=pv.Plotter(off_screen=True,window_size=o.resolution,lighting='three lights')
        self.p.set_background(self.cfg.background);self.p.enable_parallel_projection()
        self.p.enable_anti_aliasing('msaa',multi_samples=4)
        self.p.enable_depth_peeling(number_of_peels=12,occlusion_ratio=0)
        self.p.renderer.SetViewport(0,.13,1,.83)
        self.context={mode:[] for mode in ('A','B','C','D')}
        self.highlight=[];self.markers=[]
        self.context_world={};self.provenance=[]
        for i,p in enumerate(self.data['proteins']):
            matrix=np.eye(4);matrix[:3,3]=-self.midpoint
            if i==1:matrix[:3,:3]=self.matrix[:3,:3];matrix[:3,3]=self.matrix[:3,3]-self.midpoint
            self.actor_matrices.append(matrix)
            ca=p['ca'];site=self.data.get('site',(641,614))[i]
            breaks=np.flatnonzero(np.linalg.norm(np.diff(ca,axis=0),axis=1)>4.5)+1
            tubes=[]
            for indices in np.split(np.arange(len(ca)),breaks):
                if len(indices)>=2:
                    tubes.append(pv.Spline(ca[indices],n_points=len(indices)*6).tube(radius=o.tube_radius,n_sides=12))
            tube=pv.merge(tubes,merge_points=False)
            minimal=pv.Spline(ca[site-3:site+4],n_points=56).tube(radius=o.minimal_tube_radius,n_sides=12)
            for mode,mesh,opacity in [('A',self.geometry['cartoons'][i],1.),('B',self.geometry['cartoons'][i],o.faded_ribbon_opacity),
                                      ('C',tube,o.tube_opacity),('D',minimal,.35)]:
                mesh=mesh.copy()
                world=(np.c_[mesh.points,np.ones(mesh.n_points)]@matrix.T)[:,:3]
                distance=np.linalg.norm(world,axis=1)
                u=np.clip((distance-o.opaque_radius)/(o.hide_radius-o.opaque_radius),0,1)
                alpha=opacity*(1-u*u*(3-2*u));alpha[distance>=o.hide_radius]=0
                rgba=np.empty((mesh.n_points,4),dtype=np.uint8)
                rgba[:,:3]=pv.Color(self.cfg.protein_colors[i]).int_rgb;rgba[:,3]=np.round(alpha*255).astype(np.uint8)
                mesh['rgba']=rgba
                actor=self.p.add_mesh(mesh,scalars='rgba',rgb=True,smooth_shading=True,ambient=.38,specular=.25)
                actor.user_matrix=matrix;actor.visibility=False
                self.context[mode].append(actor)
                self.context_world[(mode,i)]=(mesh,distance)
            atoms,marker=self.geometry['highlights'][i]
            actor=self.p.add_mesh(atoms,color=self.cfg.highlight_colors[i],smooth_shading=True,ambient=.45,specular=.4)
            actor.user_matrix=matrix;self.highlight.append(actor)
            actor=self.p.add_mesh(marker,color=self.cfg.highlight_colors[i],smooth_shading=True,ambient=.45,specular=.45)
            actor.user_matrix=matrix;self.markers.append(actor)
            residue=p['residues'][site]
            atom_world=np.array([(matrix@np.r_[a.coord,1])[:3] for a in residue if a.element!='H'])
            self.provenance.append(dict(species_index=i,atoms=atom_world.tolist()))
        self.p.show(auto_close=False,interactive=False)
        self.mode='A';self.set_mode('A')

    def set_mode(self,mode):
        for key,actors in self.context.items():
            for a in actors:a.visibility=key==mode
        self.mode=mode

    def orient(self,q):
        self.view=q
        self.p.camera.position=q[2]*200;self.p.camera.focal_point=(0,0,0);self.p.camera.up=q[1]
        self.p.camera.parallel_scale=self.scale;self.p.reset_camera_clipping_range()
        # All heavy atoms plus sphere radii must fit inside the molecular viewport.
        for item in self.provenance:
            xyz=np.array(item['atoms'])@q.T
            if np.max(np.abs(xyz[:,1]))+self.cfg.ca_radius > self.scale*.96:
                raise ValueError('Requested magnification clips a highlighted residue.')

    def raw(self):
        self.p.render();return np.array(self.p.screenshot(return_img=True)[:,:,:3])

    def project(self,point):
        r=self.p.renderer;r.SetWorldPoint(*point,1);r.WorldToDisplay();x,y,z=r.GetDisplayPoint()
        return np.array([x,self.options.resolution[1]-y])

    @staticmethod
    def masks(image):
        r,g,b=image[:,:,0],image[:,:,1],image[:,:,2]
        return [(r<70)&(g>210)&(b>220), # cyan residue
                (r>220)&(g>210)&(b<70), # yellow residue
                (r<50)&(g>230)&(b<50), # human CA ID: green
                (r>230)&(g<50)&(b>230)] # worm CA ID: magenta

    def visibility(self):
        """Image-based visibility, separately recording target residues and CA cores.

CA reference area comes from each sphere alone; residue reference includes the
two complete highlighted residues, so self/inter-residue occlusion is retained.
Scores evaluate full-opacity ribbons (A), independently of the eventual style.
"""
        previous=self.mode;self.set_mode('A')
        actors=self.highlight+self.markers
        for a in actors:a.prop.lighting=False
        for group in self.context.values():
            for a in group:a.prop.lighting=False
        self.markers[0].prop.color='#00FF00';self.markers[1].prop.color='#FF00FF'
        actual=self.masks(self.raw());actual_counts=[int(m.sum()) for m in actual]
        for a in self.context['A']:a.visibility=False
        ideal=self.masks(self.raw());ideal_counts=[int(m.sum()) for m in ideal]
        # Target-only mask is also a label-placement obstacle; labels may not
        # cover any highlighted atom, even one hidden by the current ribbons.
        protected=np.logical_or.reduce(ideal)
        ca_areas=[]
        for a in actors:a.visibility=False
        for i in range(2):
            self.markers[i].visibility=True
            ca_areas.append(int(self.masks(self.raw())[i+2].sum()))
            self.markers[i].visibility=False
        for a in actors:a.visibility=True;a.prop.lighting=True
        for i,a in enumerate(self.markers):a.prop.color=self.cfg.highlight_colors[i]
        for group in self.context.values():
            for a in group:a.prop.lighting=True
        self.set_mode(previous)
        visible_ca=[actual_counts[i+2]/max(1,ca_areas[i]) for i in range(2)]
        whole=[(actual_counts[i]+actual_counts[i+2])/max(1,ideal_counts[i]+ideal_counts[i+2]) for i in range(2)]
        projected=[self.project(v-self.midpoint) for v in self.ca]
        return dict(human_CA_visible_fraction=visible_ca[0],worm_CA_visible_fraction=visible_ca[1],
                    human_residue_visible_fraction=whole[0],worm_residue_visible_fraction=whole[1],
                    minimum_CA_visibility=min(visible_ca),minimum_residue_visibility=min(whole),
                    projected_CA_separation_px=float(np.linalg.norm(projected[0]-projected[1])),
                    human_CA_visible_pixels=actual_counts[2],worm_CA_visible_pixels=actual_counts[3]),protected

    def annotate(self,image,title,protected):
        result=Image.fromarray(image);draw=ImageDraw.Draw(result);w,h=self.options.resolution
        draw.rectangle((0,0,w,int(.17*h)-1),fill=self.cfg.background)
        draw.rectangle((0,int(.87*h),w,h),fill=self.cfg.background)
        draw.text((40,20),title,font=font(44),fill='white')
        draw.text((40,84),'Local backbone superposition',font=font(27),fill='#CAD4DF')
        draw.text((40,951),'Corresponding positions in a conserved protein backbone',font=font(39),fill='white')
        draw.text((40,1032),'AlphaFold-predicted wild-type structures | Local backbone alignment',font=font(27),fill='#CAD4DF')
        # Pixel-accurate target silhouettes avoid bounding-box over-exclusion of
        # empty space between side chains. Clearance protects complete residues.
        obstacle=binary_dilation(protected,iterations=self.options.label_clearance_pixels)
        occupied=[];labels=[]
        for i,label in enumerate(self.data.get('residue_labels',('Human V642','C. elegans E615'))):
            anchor=self.project(self.ca[i]-self.midpoint);f=font(self.options.label_size)
            bb=draw.textbbox((0,0),label,font=f);width=bb[2]-bb[0]+26;height=70
            candidates=[]
            for radius in (65,100,145,195,250,320,400,500,600):
                for angle in np.deg2rad(np.arange(0,360,15)):
                    cx,cy=anchor+radius*np.array([np.cos(angle),np.sin(angle)])
                    x=int(cx-width/2);y=int(cy-height/2)
                    if x<25 or x+width>w-25 or y<.19*h or y+height>.84*h:continue
                    box=(x,y,x+width,y+height)
                    if obstacle[y:y+height,x:x+width].any():continue
                    if any(x<b[2]+15 and x+width>b[0]-15 and y<b[3]+15 and y+height>b[1]-15 for b in occupied):continue
                    edge=np.array([np.clip(anchor[0],x,x+width),np.clip(anchor[1],y,y+height)])
                    # Prefer short leaders plus opposite label sides if tied.
                    distance=float(np.linalg.norm(anchor-edge))
                    penalty=0 if (i==0 and x+width/2<anchor[0]) or (i==1 and x+width/2>anchor[0]) else 35
                    candidates.append((distance+penalty,box,edge,distance))
            if not candidates:raise RuntimeError('No nonoverlapping residue-label placement.')
            _,box,edge,distance=min(candidates,key=lambda v:v[0]);occupied.append(box)
            color=self.cfg.highlight_colors[i]
            draw.line([tuple(anchor),tuple(edge)],fill=color,width=2)
            draw.rounded_rectangle(box,radius=7,fill=self.cfg.background)
            draw.text((box[0]+12,box[1]+3),label,font=f,fill=color)
            # Contrasting projected sphere outlines remain at the true CA centers.
            pixels_per_A=h*.70/(2*self.scale)
            radius=self.cfg.ca_radius*pixels_per_A+2
            draw.ellipse((anchor[0]-radius,anchor[1]-radius,anchor[0]+radius,anchor[1]+radius),outline='#101820',width=5)
            draw.ellipse((anchor[0]-radius,anchor[1]-radius,anchor[0]+radius,anchor[1]+radius),outline=color,width=2)
            if i==1:
                radius-=5
                draw.ellipse((anchor[0]-radius,anchor[1]-radius,anchor[0]+radius,anchor[1]+radius),outline=color,width=2)
            labels.append(dict(label=label,box=list(box),leader_length_pixels=distance,
                               highlight_overlap_pixels=int(protected[box[1]:box[3],box[0]:box[2]].sum())))
        return result,labels

    def save(self,q,mode,path,title,protected=None):
        self.orient(q);self.set_mode(mode)
        if protected is None:_,protected=self.visibility()
        image,labels=self.annotate(self.raw(),title,protected)
        image.save(path)
        return labels

    def close(self):self.p.close()


def generate_options():
    snapshot();options=ViewOptions();renderer=FinalViewRenderer(options)
    rows=[];scan_paths=[]
    angles=[(az,el) for el in options.elevations for az in options.azimuths]+[(0.,0.)]
    try:
        for index,(az,el) in enumerate(angles,1):
            q=camera_matrix(renderer.baseline,az,el);renderer.orient(q)
            score,mask=renderer.visibility()
            path=PREVIEWS/f'final_view_scan_{index:02d}.png'
            labels=renderer.save(q,'A',path,f'View {index:02d} | Azimuth {az:g}° | Elevation {el:g}°',mask)
            rows.append(dict(view=index,azimuth=az,elevation=el,**score,labels=labels,matrix=q.tolist(),path=path.as_posix()))
            scan_paths.append(path)
        # Lexicographic ranking makes both CA spheres' visibility the primary
        # criterion, followed by complete residue visibility, then CA projection.
        best=max(rows,key=lambda r:(r['minimum_CA_visibility'],r['minimum_residue_visibility'],r['projected_CA_separation_px']))
        q=np.array(best['matrix']);renderer.orient(q);_,mask=renderer.visibility()
        candidates=[]
        for mode,title,name in [
            ('A','A | Optimized view with molecular ribbons','final_view_A_ribbons.png'),
            ('B','B | Local ribbons at 30% opacity','final_view_B_faded_ribbons.png'),
            ('C','C | Thin backbone tubes','final_view_C_backbone_tubes.png'),
            ('D','D | Minimal local backbone context','final_view_D_minimal_context.png')]:
            path=PREVIEWS/name;labels=renderer.save(q,mode,path,title,mask)
            candidates.append(dict(candidate=mode,path=path.as_posix(),labels=labels,
                camera_view_matrix=q.tolist(),parallel_scale=renderer.scale,
                residue_opacity=1.,context_opacity={'A':1.,'B':.30,'C':.35,'D':.35}[mode]))
        sheet=Image.new('RGB',(2400,1700),renderer.cfg.background);draw=ImageDraw.Draw(sheet)
        draw.text((25,15),'Final close-up camera search | same scale and local alignment',font=font(42),fill='white')
        for i,(path,row) in enumerate(zip(scan_paths,rows)):
            x=(i%5)*480;y=85+(i//5)*320
            color='#F3E329' if row['view']==best['view'] else 'white'
            draw.text((x+12,y+3),f"{row['view']:02d}  Az {row['azimuth']:g}°  El {row['elevation']:g}°",font=font(24),fill=color)
            sheet.paste(Image.open(path).resize((480,270)),(x,y+38))
            if row['view']==best['view']:draw.rectangle((x+1,y+1,x+478,y+309),outline=color,width=4)
        sheet.save(PREVIEWS/'final_view_camera_contact_sheet.png')
        comparison=Image.new('RGB',(1920,1080),renderer.cfg.background)
        for i,option in enumerate(candidates):
            comparison.paste(Image.open(recorded_relative_path(option['path'])).resize((960,540)),((i%2)*960,(i//2)*540))
        comparison.save(PREVIEWS/'final_view_ABCD_comparison.png')
        pd.DataFrame([{k:v for k,v in r.items() if k not in ('labels','matrix')} for r in rows]).to_csv(RECORD/'camera_visibility.csv',index=False)
        write_json(RECORD/'camera_views.json',rows)
        write_json(RECORD/'candidate_views.json',candidates)
        write_json(RECORD/'selected_camera.json',dict(view=best['view'],azimuth=best['azimuth'],elevation=best['elevation'],
            matrix=best['matrix'],selection='Highest minimum projected CA visibility with opaque ribbons; residue visibility and projected CA separation as tie breakers',
            parallel_scale=renderer.scale,magnification_relative_to_simplified=options.magnification_gain,
            midpoint_reference_coordinates=renderer.midpoint.tolist(),local_alignment_matrix=renderer.matrix.tolist(),
            next_movie_transition='Only 13-17 s: ease shared camera orientation to selected view; unchanged 0-13 s, fixed 17-22 s hold'))
        write_json(RECORD/'configuration.json',asdict(options))
        # Validate geometric immutability and zero distant alpha in every context.
        for (mode,index),(mesh,distance) in renderer.context_world.items():
            assert (mesh['rgba'][distance>=options.hide_radius,3]==0).all()
        assert np.array_equal(renderer.matrix,renderer.data['fits']['local']['matrix'])
        assert all(label['highlight_overlap_pixels']==0 for c in candidates for label in c['labels'])
        preserved=preservation_check()
        result=dict(best_view=best['view'],azimuth=best['azimuth'],elevation=best['elevation'],
            opaque_ribbon_human_CA_visible_fraction=best['human_CA_visible_fraction'],
            opaque_ribbon_worm_CA_visible_fraction=best['worm_CA_visible_fraction'],
            camera_orientations=len(rows),candidate_images=[c['path'] for c in candidates],
            label_overlap_pixels=0,preserved_previous_files=preserved,movies_rendered=0)
        write_json(RECORD/'static_preview_status.json',result)
        return result
    finally:renderer.close()
