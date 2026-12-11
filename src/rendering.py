"""Backbone-derived cartoons and a reusable, off-screen molecular scene.

P-SEA assigns secondary structure; carbonyl vectors orient elliptical ribbons.
Splines interpolate display geometry only. Original atoms are never modified.
"""
from pathlib import Path
import json
import time
import numpy as np
import pyvista as pv
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from biotite.structure.io.pdb import PDBFile
import biotite.structure as bst
from PIL import Image, ImageDraw, ImageFont
from src.structure_utils import write_json


def unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def secondary_structure(protein):
    atoms = PDBFile.read(protein['source']).get_structure(model=1)
    values = bst.annotate_sse(atoms)
    if values.dtype.kind in 'iu':
        values = bst.PSeaElement.to_symbols(values)
    values = np.asarray(values).astype('U1')
    if len(values) != len(protein['residues']):
        raise ValueError('Secondary-structure assignment does not match residue count.')
    return values


def ribbon_segment(ca, carbonyl, sse, cfg, *, samples_per_interval=6, ring_sides=12):
    """Continuous ribbon/tube with beta arrowheads and carbonyl-informed frames."""
    n = len(ca)
    knots = np.arange(n, dtype=float)
    u = np.linspace(0, n-1, (n-1)*samples_per_interval+1)
    curve = CubicSpline(knots, ca, axis=0)
    points, tangent = curve(u), unit(curve(u, 1))
    orient = carbonyl.copy()
    # Ribbon orientation is axial: flip arbitrary sign before smoothing.
    for i in range(1,n):
        if np.dot(orient[i], orient[i-1]) < 0:
            orient[i] *= -1
    orient = gaussian_filter1d(orient, 0.8, axis=0)
    orient = CubicSpline(knots, orient, axis=0)(u)
    orient -= (orient*tangent).sum(1)[:,None]*tangent
    for i in range(len(orient)):
        if np.linalg.norm(orient[i]) < 1e-6:
            trial = np.cross(tangent[i], [0,1,0])
            orient[i] = trial if np.linalg.norm(trial) > 1e-6 else np.cross(tangent[i],[1,0,0])
    width_axis = unit(orient)
    for i in range(1,len(width_axis)):
        if np.dot(width_axis[i],width_axis[i-1]) < 0:
            width_axis[i] *= -1
    normal = unit(np.cross(tangent,width_axis))
    widths = np.full(n, cfg.tube_radius)
    heights = np.full(n, cfg.tube_radius)
    widths[sse=='a'] = cfg.helix_width
    widths[sse=='b'] = cfg.strand_width
    heights[sse!='c'] = cfg.ribbon_thickness
    widths = np.interp(u,knots,gaussian_filter1d(widths,0.5))
    heights = np.interp(u,knots,gaussian_filter1d(heights,0.5))
    # A broad shoulder and taper at the C-terminal end conveys strand direction.
    for end in range(n):
        if sse[end] == 'b' and (end == n-1 or sse[end+1] != 'b'):
            arrow = (u >= end-1.4) & (u <= end+0.35)
            fraction = (u[arrow]-(end-1.4))/1.75
            widths[arrow] = cfg.strand_width*(1.8*(1-fraction)+0.06)
            heights[arrow] = cfg.ribbon_thickness
    theta = np.linspace(0,2*np.pi,ring_sides,endpoint=False)
    ring = (points[:,None,:] + widths[:,None,None]*np.cos(theta)[None,:,None]*width_axis[:,None,:]
            + heights[:,None,None]*np.sin(theta)[None,:,None]*normal[:,None,:])
    count = len(theta)
    faces = []
    for k in range(len(points)-1):
        for j in range(count):
            a = k*count+j; b=k*count+(j+1)%count
            faces.extend([4,a,b,b+count,a+count])
    faces.extend([count,*list(range(count-1,-1,-1))])
    faces.extend([count,*list(range((len(points)-1)*count,len(points)*count))])
    mesh = pv.PolyData(ring.reshape(-1,3), faces).triangulate()
    return mesh.compute_normals(auto_orient_normals=True, split_vertices=False)


def cartoon(protein,cfg):
    sse = secondary_structure(protein)
    ca = protein['ca']
    vectors = np.array([r['O'].coord-r['C'].coord if 'O' in r and 'C' in r
                        else np.array([1.,0.,0.]) for r in protein['residues']])
    cuts = np.flatnonzero(np.linalg.norm(np.diff(ca,axis=0),axis=1) > 4.5)+1
    meshes = []
    for indices in np.split(np.arange(len(ca)),cuts):
        if len(indices) >= 3:
            meshes.append(ribbon_segment(ca[indices],vectors[indices],sse[indices],cfg))
        elif len(indices) == 2:
            meshes.append(pv.Line(*ca[indices]).tube(radius=cfg.tube_radius))
        else:
            meshes.append(pv.Sphere(radius=cfg.tube_radius,center=ca[indices[0]]))
    mesh = pv.merge(meshes, merge_points=False)
    return mesh, sse, len(cuts)


def residue_mesh(residue,cfg, *, atom_color=None):
    atoms = [a for a in residue if a.element != 'H' and
             (not cfg.sidechain_only or a.name not in ('N','CA','C','O','OXT'))]
    # Glycine has no heavy side chain.  Keep it visible with its real
    # backbone atoms when a side-chain-only presentation is requested.
    if not atoms and residue.resname == 'GLY':
        atoms = [a for a in residue if a.element != 'H' and a.name in ('N','CA','C','O','OXT')]
    if not atoms:
        raise ValueError('No atoms selected for variant highlight.')
    covalent = dict(C=0.76,N=0.71,O=0.66,S=1.05)
    vdw = dict(C=1.70,N=1.55,O=1.52,S=1.80)
    pieces = [pv.Sphere(radius=cfg.atom_radius*vdw.get(a.element,1.7)/1.7,
                        center=a.coord,theta_resolution=16,phi_resolution=16) for a in atoms]
    if atom_color is not None:
        for mesh, atom in zip(pieces, atoms, strict=True):
            mesh.cell_data['display_rgb'] = np.tile(np.asarray(atom_color(atom), dtype=np.uint8), (mesh.n_cells, 1))
    for i,a in enumerate(atoms):
        for b in atoms[i+1:]:
            distance = np.linalg.norm(a.coord-b.coord)
            if 0.4 < distance <= covalent.get(a.element,0.76)+covalent.get(b.element,0.76)+0.4:
                if atom_color is None:
                    pieces.append(pv.Line(a.coord,b.coord).tube(radius=cfg.stick_radius,n_sides=10))
                else:
                    midpoint = (a.coord + b.coord) / 2
                    for atom in (a, b):
                        mesh = pv.Line(atom.coord, midpoint).tube(radius=cfg.stick_radius, n_sides=12, capping=False)
                        mesh.cell_data['display_rgb'] = np.tile(np.asarray(atom_color(atom), dtype=np.uint8), (mesh.n_cells, 1))
                        pieces.append(mesh)
    return pv.merge(pieces,merge_points=False)


def make_geometry(analysis,cfg):
    cartoons, highlights, assignments = [],[],[]
    for i,p in enumerate(analysis['proteins']):
        mesh,sse,breaks = cartoon(p,cfg)
        highlight = residue_mesh(p['residues'][analysis['site'][i]],cfg)
        if i == 1:
            for m in (mesh,highlight):
                m.points = m.points @ analysis['rotation']+analysis['translation']
        cartoons.append(mesh); highlights.append(highlight)
        assignments.append(dict(accession=p['accession'], method='Biotite P-SEA', breaks=breaks,
                                helix=int(sum(sse=='a')),strand=int(sum(sse=='b')),coil=int(sum(sse=='c'))))
        import pandas as pd
        pd.DataFrame(dict(residue=np.arange(1,len(sse)+1),aa=list(p['sequence']),secondary_structure=sse,
                          chain=[r.parent.id for r in p['residues']],plddt=p['plddt'])).to_csv(
            f'output/analysis/{p["accession"]}_secondary_structure.csv',index=False)
        atom_rows = [dict(chain=r.parent.id,residue=r.id[1],resname=r.resname,atom=a.name,
                         element=a.element,x=float(a.coord[0]),y=float(a.coord[1]),z=float(a.coord[2]),
                         plddt=float(a.bfactor),backbone=a.name in ('N','CA','C','O','OXT'))
                     for r in p['residues'] for a in r]
        pd.DataFrame(atom_rows).to_csv(f'output/analysis/{p["accession"]}_atoms.csv',index=False)
    write_json('output/analysis/cartoon_summary.json',assignments)
    return dict(cartoons=cartoons, highlights=highlights, assignments=assignments)


def font(size, italic=False):
    name = 'ariali.ttf' if italic else 'arial.ttf'
    # Font is read from Windows; project outputs still stay inside the workspace.
    path = Path('C:/Windows/Fonts')/name
    return ImageFont.truetype(str(path),int(size)) if path.exists() else ImageFont.load_default(size=int(size))


class MolecularScene:
    """Generate meshes once; move actors rigidly for every static/animation frame."""
    def __init__(self,analysis,geometry,cfg,resolution=None,off_screen=True):
        self.analysis,self.geometry,self.cfg = analysis,geometry,cfg
        self.resolution = tuple(resolution or cfg.resolution)
        self.plotter = pv.Plotter(off_screen=off_screen,window_size=self.resolution,lighting='three lights')
        self.plotter.set_background(cfg.background)
        self.plotter.enable_anti_aliasing('msaa',multi_samples=4)
        self.plotter.enable_depth_peeling(number_of_peels=4,occlusion_ratio=0.0)
        self.plotter.enable_parallel_projection()
        # Reserve clear bands for title/legend and scientific annotations.
        self.plotter.renderer.SetViewport(0.0,0.17,1.0,0.80)
        self.actors=[]; self.highlights=[]
        for i in range(2):
            actor=self.plotter.add_mesh(geometry['cartoons'][i],color=cfg.colors[i],smooth_shading=True,
                      opacity=cfg.opacity,specular=cfg.specular,specular_power=25,ambient=cfg.ambient)
            self.actors.append(actor)
            color=cfg.secondary_highlight if i==1 and cfg.secondary_highlight else cfg.highlight
            self.highlights.append(self.plotter.add_mesh(geometry['highlights'][i],color=color,
                      smooth_shading=True,specular=0.5,ambient=0.4))
        all_ca = np.vstack([analysis['proteins'][0]['ca'],
                           analysis['proteins'][1]['ca']@analysis['rotation']+analysis['translation']])
        # pLDDT-filtered PCA gives a stable overview without stretching coordinates.
        h=analysis['proteins'][0]
        core=h['ca'][h['plddt']>=cfg.min_plddt]
        _,_,vt=np.linalg.svd(core-core.mean(0))
        basis=vt[[1,0,2]].T
        if np.linalg.det(basis)<0: basis[:,2]*=-1
        self.base=basis@Rotation.from_euler('xyz',cfg.initial_orientation,degrees=True).as_matrix().T
        self.center=(all_ca.min(0)+all_ca.max(0))/2
        centered=(all_ca-self.center)@self.base
        self.radius=float(np.max(np.linalg.norm(centered,axis=1)))
        self.separation=float(cfg.separation or (np.ptp(centered[:,0])+15))
        self.site_points=np.array([analysis['proteins'][0]['ca'][analysis['site'][0]],
              analysis['proteins'][1]['ca'][analysis['site'][1]]@analysis['rotation']+analysis['translation']])
        self.site_center=self.site_points.mean(0)
        effective_aspect=self.resolution[0]/(self.resolution[1]*0.63)
        self.scale=max(np.ptp(centered[:,1])*0.56,
                       (self.separation+2*self.radius)/effective_aspect*0.55)
        self.plotter.render()
        self.backend={'window':self.plotter.render_window.GetClassName(),
                      'capabilities':self.plotter.render_window.ReportCapabilities().split('OpenGL extensions:')[0].strip(),
                      'off_screen':off_screen,'antialiasing':'MSAA 4x','depth_peeling':True,
                      'geometry':'P-SEA cartoons; carbonyl-oriented ribbons, strand arrowheads, tubular loops'}

    def transform(self,rotation,offset):
        # Column-vector matrices for VTK actors; complete mesh remains rigid.
        m=np.eye(4); m[:3,:3]=rotation; m[:3,3]=offset-rotation@self.center
        return m

    def camera(self,focus,scale):
        direction=unit(self.cfg.camera_direction)
        self.plotter.camera.position=focus+direction*max(400,self.radius*5)
        self.plotter.camera.focal_point=focus
        self.plotter.camera.up=self.cfg.camera_up
        self.plotter.camera.parallel_scale=float(scale)
        self.plotter.reset_camera_clipping_range()

    def project(self,point):
        renderer=self.plotter.renderer
        renderer.SetWorldPoint(*point,1); renderer.WorldToDisplay()
        x,y,_=renderer.GetDisplayPoint()
        return (x,self.resolution[1]-y)

    def overlay(self,image,mode,time_seconds,show_highlight,transformed_sites):
        cfg=self.cfg; w,h=self.resolution; s=h/1080
        result=Image.fromarray(image[:,:,:3]); draw=ImageDraw.Draw(result)
        draw.rectangle((0,0,w,int(h*.20)-1),fill=cfg.background)
        draw.rectangle((0,int(h*.83),w,h),fill=cfg.background)
        def text(x,y,label,color=None,size=None,italic=False):
            draw.text((int(x*w),int(y*h)),label,fill=color or cfg.text_color,
                      font=font((size or cfg.font_size)*s,italic),stroke_width=0)
        phase1=mode=='side_by_side' or (mode=='timeline' and time_seconds<sum(cfg.phases[:1]))
        text(.035,.028,'PNPT1  |  Ortholog structure comparison',size=cfg.font_size*1.3)
        if mode=='timeline':
            from src.animation import smooth
            progress=smooth((time_seconds-cfg.phases[0])/cfg.phases[1])
            for i in range(2):
                x=(.14 if i==0 else .60)*(1-progress)+.035*progress
                y=.11*(1-progress)+(.105+i*.04)*progress
                text(x,y,cfg.names[i],cfg.colors[i],size=cfg.font_size*(1.3-.3*progress),italic=i==1)
        elif phase1:
            text(.14,.11,cfg.names[0],cfg.colors[0],size=cfg.font_size*1.3)
            text(.60,.11,cfg.names[1],cfg.colors[1],size=cfg.font_size*1.3,italic=True)
        else:
            for i in range(2):
                if mode in ('human','worm') and i != (mode=='worm'): continue
                text(.035,.105+i*.04,cfg.names[i],cfg.colors[i],italic=i==1)
        if mode=='timeline' and time_seconds < sum(cfg.phases[:2]):
            title='Independent rotation' if phase1 else 'Rigid-body structural convergence'
        else:
            labels=[f"{'human' if i==0 else 'worm'} {p['sequence'][self.analysis['site'][i]]}{self.analysis['site'][i]+1}"
                    for i,p in enumerate(self.analysis['proteins'])]
            title='Corresponding variant site: '+ ' / '.join(labels[::-1])
        if mode not in ('human','worm','side_by_side','superimposed'):
            text(.035,.83,title,size=cfg.font_size*1.05)
        stats=self.analysis['structural']; seq=self.analysis['sequence']
        text(.035,.905,f"Sequence identity {seq['identity_percent']:.1f}%   |   Refined core RMSD {stats['refined_rmsd']:.2f} A ({stats['refined_pairs']}/{stats['total_pairs']} pairs)",size=cfg.font_size*.82)
        text(.035,.95,'Wild-type AlphaFold monomers | Deletion effects and functional oligomer not modeled',size=cfg.font_size*.72)
        text(.64,.95,f"All-pair RMSD {stats['all_pairs_rmsd']:.2f} A",size=cfg.font_size*.72)
        if show_highlight>0:
            for i,point in enumerate(transformed_sites):
                if (not cfg.highlight_both and i != cfg.reference_index) or (mode in ('human','worm') and i != (mode=='worm')): continue
                p=self.analysis['proteins'][i]; index=self.analysis['site'][i]
                label=f"{'Human' if i==0 else 'C. elegans'} {p['sequence'][index]}{index+1}"
                x,y=(.05,.32) if i==0 else (.76,.42)
                px,py=self.project(point)
                if -w < px < 2*w and -h < py < 2*h:
                    anchor=((x+.12)*w,(y+.04)*h)
                    draw.line([anchor,(px,py)],fill=cfg.highlight,width=max(1,round(2*s)))
                    r=4*s; draw.ellipse((px-r,py-r,px+r,py+r),fill=cfg.highlight)
                text(x,y,label,cfg.highlight,size=cfg.font_size*1.1,italic=i==1)
        return np.asarray(result)

    def frame(self,time_seconds=0,mode='timeline'):
        from src.animation import timeline
        cfg=self.cfg
        state=timeline(time_seconds,cfg)
        if mode=='timeline':
            angle=state['angle']; spread=state['spread']; zoom=state['zoom']; reveal=state['highlight']; opacity=state['opacity']
        else:
            angle=0; spread=float(mode=='side_by_side'); zoom=float(mode=='closeup')
            reveal=float(mode in ('highlighted','closeup')); opacity=cfg.close_opacity if zoom else cfg.opacity
        rot=Rotation.from_rotvec(unit(cfg.rotation_axis)*np.deg2rad(angle)).as_matrix()@self.base.T
        site_display=rot@(self.site_center-self.center)
        focus=site_display*zoom if cfg.focal_point is None else np.asarray(cfg.focal_point)*zoom
        scale=self.scale*((1-zoom)+zoom*cfg.final_zoom)
        transformed_sites=[]
        for i in range(2):
            offset=np.array([(-.5 if i==0 else .5)*self.separation*spread,0,0])
            m=self.transform(rot,offset)
            visible=mode not in ('human','worm') or i==int(mode=='worm')
            self.actors[i].user_matrix=m; self.actors[i].visibility=visible
            self.actors[i].prop.opacity=opacity
            self.highlights[i].user_matrix=m
            self.highlights[i].visibility=bool(visible and reveal>0 and (cfg.highlight_both or i==cfg.reference_index))
            self.highlights[i].prop.opacity=reveal
            transformed_sites.append((m@np.r_[self.site_points[i],1])[:3])
        self.camera(focus,scale)
        self.plotter.render()
        img=self.plotter.screenshot(return_img=True)
        return self.overlay(img,mode,time_seconds,reveal,transformed_sites)

    def close(self):
        self.plotter.close()


def static_previews(scene):
    out=Path('output/previews'); out.mkdir(parents=True,exist_ok=True)
    files=[]
    for index,mode in enumerate(('human','worm','side_by_side','superimposed','highlighted','closeup'),1):
        path=out/f'{index:02d}_{mode}.png'
        Image.fromarray(scene.frame(mode=mode)).save(path)
        files.append(path)
    write_json('output/analysis/rendering_backend.json',scene.backend)
    return files
