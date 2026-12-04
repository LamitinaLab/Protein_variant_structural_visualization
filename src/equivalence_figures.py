"""Publication figures and new close-ups. Never overwrites original previews."""
from pathlib import Path
import numpy as np
import pandas as pd
import pyvista as pv
from PIL import Image,ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.rendering import cartoon,font,unit
from src.config import Config
from src.equivalence import local_alignment_text
from src.structure_utils import write_json


def analysis_figures(data):
    cfg=data['cfg'];out=Path(cfg.outdir); previews=Path('output/previews')
    colors=('#387FD9','#E58B35')
    fig,ax=plt.subplots(figsize=(11,4),layout='constrained')
    for i,(accession,group) in enumerate(data['confidence'].groupby('accession',sort=False)):
        ax.plot(group.offset,group.plddt,'o-',label=f"{'Human V642' if i==0 else 'C. elegans E615'}",color=colors[i],markersize=3)
    ax.axvline(0,color='gray',ls='--',lw=1);ax.axhline(70,color='gray',ls=':',lw=1)
    ax.set(xlabel='Residue offset from the site (separate protein numbering)',ylabel='AlphaFold pLDDT',ylim=(50,100),
           title='Local confidence in the full-length wild-type AlphaFold monomers')
    ax.legend();fig.savefig(previews/'v2_local_plddt.png',dpi=220);fig.savefig(out/'local_plddt.svg');plt.close(fig)
    # Sequence and independently derived structural registers, with exact residue labels.
    fig,axes=plt.subplots(3,1,figsize=(18,9),layout='constrained')
    for ax,cols,title in zip(axes,[data['sequence_columns'],data['tm']['columns'],data['domain_tm']['columns']],
            ['Sequence alignment (global BLOSUM62): V642 maps to E615',
             'Independent full-monomer TM-align: V642 maps to D616',
             'Independent isolated-domain TM-align: V642 maps to E615']):
        chosen,hs,marks,ws=local_alignment_text(cols,data['proteins'],cfg.human_site,worm_site=cfg.worm_site)
        ax.set_xlim(-12,len(chosen)+1);ax.set_ylim(-.6,2.9);ax.axis('off');ax.set_title(title,loc='left',fontsize=15,fontweight='bold')
        ax.text(-12,1.5,'Human',fontsize=12);ax.text(-12,0,'Worm',fontsize=12)
        for k,((i,j),a,b,m) in enumerate(zip(chosen,hs,ws,marks)):
            for index,y,aa,site,color in [(i,1.5,a,cfg.human_site,'#26E6FF'),(j,0,b,cfg.worm_site,'#F3E329')]:
                target=index==site-1
                ax.text(k,y,aa,ha='center',va='center',fontfamily='monospace',fontsize=14,fontweight='bold' if target else 'normal',
                        bbox=dict(facecolor=color,edgecolor='none',pad=2) if target else None)
                if index>=0 and ((index+1)%5==0 or target):
                    ax.text(k,y+.44,str(index+1),ha='center',fontsize=8,color='#333333',fontweight='bold' if target else 'normal')
            ax.text(k,.75,m,ha='center',fontfamily='monospace',fontsize=12,color='#444444')
    fig.supxlabel('| identical   : conservative (BLOSUM62 > 0)   . other substitution   - gap; cyan = human V642, yellow = worm E615',fontsize=11)
    fig.savefig(previews/'v2_sequence_structural_registers.png',dpi=200)
    fig.savefig(out/'sequence_structural_registers.svg');plt.close(fig)
    # Compact held-out fit sensitivity: distance and neighborhood RMSD, not a score ranking.
    subset=data['comparison'].loc[data['comparison'].method.str.match(r'local_\d+_guard2_N_CA_C_sequence$')]
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
    x=[int(n.split('_')[1]) for n in subset.method]
    ax.plot(x,subset.variant_ca_distance_A,'o-',label='Held-out E615 / V642 C-alpha distance')
    ax.plot(x,subset.rmsd_A,'s-',label='Fitted backbone RMSD')
    ax.set(xlabel='Human sequence-window half-width (residues)',ylabel='Distance (Å)',xticks=x,
           title='Local-fit sensitivity: target regions excluded, no outlier rejection')
    ax.legend();fig.savefig(previews/'v2_local_fit_sensitivity.png',dpi=220);plt.close(fig)


def atom_mesh(residue,cfg,mode='complete',ca_only=False):
    allowed=dict(complete=None,sidechain={'CB','CG','CG1','CG2','CD','OE1','OE2'},
                 backbone={'N','CA','C','O','OXT'},ca={'CA'})
    if mode not in allowed: raise ValueError('Representation must be complete, sidechain, backbone, or ca')
    atoms=[a for a in residue if a.element!='H' and
           ((mode=='sidechain' and a.name not in {'N','CA','C','O','OXT'}) or
            (mode!='sidechain' and (allowed[mode] is None or a.name in allowed[mode])))]
    pieces=[]
    for a in atoms:
        if a.name=='CA':continue
        pieces.append(pv.Sphere(radius=cfg.atom_radius,center=a.coord,theta_resolution=20,phi_resolution=20))
    cov=dict(C=.76,O=.66,N=.71,S=1.05)
    for i,a in enumerate(atoms):
        for b in atoms[i+1:]:
            if .4<np.linalg.norm(a.coord-b.coord)<cov.get(a.element,.76)+cov.get(b.element,.76)+.4:
                pieces.append(pv.Line(a.coord,b.coord).tube(radius=cfg.stick_radius,n_sides=12))
    # CA markers always shown for distance measurement, including side-chain-only mode.
    ca=pv.Sphere(radius=cfg.ca_radius,center=residue['CA'].coord,theta_resolution=24,phi_resolution=24)
    return pv.merge(pieces,merge_points=False) if pieces else None,ca


class LocalComparison:
    """Reusable native meshes transformed rigidly under each saved fit."""
    def __init__(self,data):
        self.data=data;self.cfg=data['cfg'];self.base_cfg=Config()
        self.meshes=[cartoon(p,self.base_cfg)[0] for p in data['proteins']]
        h=data['proteins'][0];idx=self.cfg.human_site-1
        local=h['ca'][idx-10:idx+11];_,_,vt=np.linalg.svd(local-local.mean(0))
        self.views=[(vt[2],vt[1]),(vt[0],vt[1]),(vt[1],vt[2])]
        self.scale=self.cfg.local_radius*.72

    def draw(self,method,filename,view=0,backbone=False,hide_distant=False,alternative=None,representation=None):
        cfg=self.cfg;data=self.data;fit=data['fits'][method];r,t=fit['rotation'],fit['translation']
        h,w=data['proteins'];hs,ws=cfg.human_site-1,cfg.worm_site-1
        ca=np.array([h['ca'][hs],w['ca'][ws]@r+t]);center=ca.mean(0)
        p=pv.Plotter(off_screen=True,window_size=(1920,1080),lighting='three lights')
        p.set_background('#101820');p.enable_parallel_projection();p.enable_anti_aliasing('msaa',multi_samples=4)
        p.enable_depth_peeling(number_of_peels=8,occlusion_ratio=0)
        p.renderer.SetViewport(0,.13,1,.84)
        matrices=[]
        for i,protein in enumerate(data['proteins']):
            matrix=np.eye(4);matrix[:3,:3]=np.eye(3) if i==0 else r.T
            matrix[:3,3]=-center if i==0 else t-center;matrices.append(matrix)
            if backbone:
                site=hs if i==0 else ws
                # Native-coordinate backbone tubes; disconnected segments remain split.
                points=protein['ca'][site-8:site+9]
                mesh=pv.Spline(points,n_points=len(points)*8).tube(radius=.18,n_sides=12)
            else:mesh=self.meshes[i].copy()
            world=(np.c_[mesh.points,np.ones(mesh.n_points)]@matrix.T)[:,:3]
            distance=np.linalg.norm(world,axis=1)
            u=np.clip((distance-cfg.full_opacity_radius)/(cfg.fade_radius-cfg.full_opacity_radius),0,1)
            alpha=1-(1-(0 if hide_distant else cfg.distant_opacity))*(u*u*(3-2*u))
            if hide_distant:alpha[distance>=cfg.fade_radius]=0
            color=np.array(pv.Color(self.base_cfg.colors[i]).int_rgb,dtype=np.uint8)
            rgba=np.empty((mesh.n_points,4),dtype=np.uint8);rgba[:,:3]=color;rgba[:,3]=np.round(alpha*255).astype(np.uint8)
            mesh['local_rgba']=rgba
            actor=p.add_mesh(mesh,scalars='local_rgba',rgb=True,smooth_shading=True,ambient=.35,specular=.25)
            actor.user_matrix=matrix
        highlights=[(0,hs,cfg.human_highlight),(1,ws,cfg.worm_highlight)]
        if alternative is not None:highlights.append((1,alternative-1,cfg.alternative_highlight))
        for i,index,color in highlights:
            residue=data['proteins'][i]['residues'][index]
            m,cam=atom_mesh(residue,cfg,mode=representation or ('backbone' if backbone else cfg.representation))
            if m is not None:p.add_mesh(m,color=color,smooth_shading=True,ambient=.45,specular=.4).user_matrix=matrices[i]
            p.add_mesh(cam,color=color,smooth_shading=True,ambient=.45,specular=.45).user_matrix=matrices[i]
        direction,up=self.views[view]
        p.camera.position=direction*150;p.camera.focal_point=(0,0,0);p.camera.up=up;p.camera.parallel_scale=self.scale
        p.show(auto_close=False,interactive=False);p.reset_camera_clipping_range();p.render()
        image=Image.fromarray(p.screenshot(return_img=True)[:,:,:3]);draw=ImageDraw.Draw(image)
        draw.rectangle((0,0,1920,173),fill='#101820');draw.rectangle((0,940,1920,1080),fill='#101820')
        names={'global_sequence_refined':'Original global alignment','global_TM_align':'Independent global TM-align',
               'domain_sequence':'Domain-level alignment | KH','domain_TM_independent':'Independent KH-domain correspondence',
               'local_10_guard2_N_CA_C_sequence':'Local backbone alignment | ±10 residues, ±2 target exclusion'}
        title=names.get(method,method)
        draw.text((40,20),title,font=font(38),fill='white')
        rec=fit['record']
        draw.text((40,76),f"Fit RMSD {rec['rmsd_A']:.2f} Å | {rec['fitted_residues']} residues, {rec['fitted_atoms']} atoms | targets excluded" if rec['excluded_guard']>=0
                  else f"Fit RMSD {rec['rmsd_A']:.2f} Å | {rec['fitted_residues']} residues | global transform",font=font(27),fill='#C9D4DD')
        draw.text((40,122),'Human PNPT1',font=font(26),fill=self.base_cfg.colors[0])
        draw.text((260,122),'C. elegans PNPT-1',font=font(26,True),fill=self.base_cfg.colors[1])
        def project(point):
            renderer=p.renderer;renderer.SetWorldPoint(*point,1);renderer.WorldToDisplay();x,y,z=renderer.GetDisplayPoint()
            return np.array([x,1080-y])
        projected=[project(point-center) for point in ca]
        # Screen-projected line joins actual CA coordinates; annotation uses 3D distance.
        def dashed(a,b,color='white'):
            length=np.linalg.norm(b-a);steps=max(1,int(length/12))
            for k in range(steps):
                aa=a+(b-a)*k/steps;bb=a+(b-a)*min(1,(k+.55)/steps)
                draw.line([tuple(aa),tuple(bb)],fill=color,width=3)
        dashed(*projected)
        for point,color in zip(projected,(cfg.human_highlight,cfg.worm_highlight)):
            draw.ellipse((point[0]-6,point[1]-6,point[0]+6,point[1]+6),outline=color,width=2)
        occupied=[]
        def label(anchor,text,color,preferred):
            f=font(33);box=draw.textbbox((0,0),text,font=f);width=box[2]-box[0]+22;height=46
            x=float(np.clip(anchor[0]+preferred[0],25,1890-width));y=float(np.clip(anchor[1]+preferred[1],185,890))
            for _ in range(8):
                if not any(x<b[2] and x+width>b[0] and y<b[3] and y+height>b[1] for b in occupied):break
                y=float(np.clip(y+55,185,890))
            box=(x,y,x+width,y+height);occupied.append(box)
            nearest=np.array([np.clip(anchor[0],x,x+width),np.clip(anchor[1],y,y+height)])
            draw.line([tuple(anchor),tuple(nearest)],fill=color,width=2)
            draw.rounded_rectangle(box,radius=7,fill='#101820')
            draw.text((x+10,y+3),text,font=f,fill=color)
        label(projected[0],'Human V642',cfg.human_highlight,(-255,-95))
        label(projected[1],'C. elegans E615',cfg.worm_highlight,(65,60))
        # Always readable even when the two CA spheres almost coincide.
        distance=float(np.linalg.norm(ca[0]-ca[1]))
        draw.text((1200,75),f'Cα separation: {distance:.2f} Å',font=font(36),fill='white')
        if alternative is not None:
            alt=w['ca'][alternative-1]@r+t
            altxy=project(alt-center);dashed(projected[0],altxy,'#E0D4E0')
            label(altxy,f'Worm {w["sequence"][alternative-1]}{alternative}',cfg.alternative_highlight,(-260,85))
            draw.text((1200,121),f'V642–{w["sequence"][alternative-1]}{alternative}: {np.linalg.norm(ca[0]-alt):.2f} Å',font=font(27),fill=cfg.alternative_highlight)
        mode='Backbone only; immediate ±8-residue segments' if backbone else f'Spatial fade: opaque ≤{cfg.full_opacity_radius:g} Å; '+('hidden' if hide_distant else f'{cfg.distant_opacity*100:g}%')+f' beyond {cfg.fade_radius:g} Å'
        draw.text((40,955),mode+' | enlarged Cα markers',font=font(26),fill='white')
        draw.text((40,1004),'Wild-type AlphaFold monomers | Deletion effects and functional equivalence not modeled',font=font(25),fill='#C9D4DD')
        draw.text((40,1045),'Screen-facing labels; distances computed in 3D; identical camera scale and orientation across fits',font=font(21),fill='#A8B8C5')
        path=Path('output/previews')/filename;image.save(path);p.close()
        return path


def improved_previews(data):
    scene=LocalComparison(data);paths=[]
    for method,name in [('global_sequence_refined','v2_01_global_closeup.png'),('domain_sequence','v2_02_domain_closeup.png'),
                         ('local_10_guard2_N_CA_C_sequence','v2_03_local_backbone_closeup.png')]:
        paths.append(scene.draw(method,name))
    local='local_10_guard2_N_CA_C_sequence'
    paths.append(scene.draw(local,'v2_04_backbone_only.png',backbone=True,hide_distant=True))
    for view in range(3):paths.append(scene.draw(local,f'v2_05_orthogonal_{view+1}.png',view=view,hide_distant=True))
    paths.append(scene.draw('domain_sequence','v2_06_alternative_D616.png',alternative=616,hide_distant=True))
    paths.append(scene.draw('global_sequence_refined','v2_08_global_distant_hidden.png',hide_distant=True))
    # Presentation comparison: same camera scale, direction and annotations.
    composite=Image.new('RGB',(2880,620),'#101820');draw=ImageDraw.Draw(composite)
    for i,path in enumerate(paths[:3]):
        draw.text((i*960+20,10),['Global','KH domain','Local backbone (held out)'][i],font=font(28),fill='white')
        composite.paste(Image.open(path).resize((960,540)),(i*960,60))
    path=Path('output/previews/v2_07_comparative_summary.png');composite.save(path);paths.append(path)
    write_json(Path(data['cfg'].outdir)/'revised_preview_manifest.json',[str(p) for p in paths])
    return paths
