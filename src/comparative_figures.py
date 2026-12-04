"""Reusable vector-ready contact and wild-type side-chain comparison panels."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.pipeline import load_inputs,load_summary
from src.run_config import load_configuration


def save(fig,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=240,facecolor=fig.get_facecolor(),bbox_inches='tight')
    fig.savefig(path.with_suffix('.svg'),facecolor=fig.get_facecolor(),bbox_inches='tight')
    plt.close(fig)
    return [path,path.with_suffix('.svg')]


def projected_structures(config,root):
    h,w=load_inputs(config,root);s=load_summary(root)
    m=np.array(json.loads((Path(root)/'analysis/transforms/local.json').read_text())['matrix'])
    q=np.array(json.loads((Path(root)/'analysis/final_camera_selection.json').read_text())['matrix'])
    trans=lambda xyz:(np.c_[np.asarray(xyz),np.ones(len(xyz))]@m.T)[:,:3]
    return h,w,s,q,trans


def draw_atom(ax,xy,color,size=135,z=5):
    ax.scatter([xy[0]],[xy[1]],s=size,c=[color],edgecolors='white',linewidths=.65,zorder=z)


def make_contact_figure(root,record):
    out=Path(root)/'figures';rows=record['contact_comparison']['shared_5_details']
    fig,ax=plt.subplots(figsize=(12,7));fig.patch.set_facecolor('#101820');ax.set_facecolor('#101820')
    for y,r in enumerate(rows):
        h=r['human_distance_A'];w=r['worm_distance_A']
        ax.plot([h,w],[y,y],color='#667786',linewidth=1.3,zorder=1)
        ax.scatter(h,y,color='#26E6FF',s=75,zorder=3)
        ax.scatter(w,y,color='#F3E329',s=75,zorder=3)
    ax.axvline(4,color='white',alpha=.5,linestyle='--',linewidth=1)
    ax.axvline(5,color='white',alpha=.4,linestyle=':',linewidth=1)
    ax.set_yticks(range(len(rows)),[f"{r['human_aa']}{r['human_residue']}  /  {r['worm_aa']}{r['worm_residue']}" for r in rows])
    ax.invert_yaxis();ax.set_xlim(2,5.5)
    ax.set_xlabel('Minimum asparagine side-chain to neighbor heavy-atom distance (Å)',color='white',fontsize=13)
    ax.tick_params(colors='white',labelsize=12);ax.spines[:].set_color('#7E8E9A')
    ax.set_title('Matched wild-type asparagine contact environments',color='white',fontsize=18,pad=18)
    fig.text(.77,.91,'● Human N299',color='#26E6FF',fontsize=12)
    fig.text(.77,.87,'● Worm N296',color='#F3E329',fontsize=12)
    fig.text(.1,.02,'All 11 contacts occur at matched sequence positions; residue chemistry can differ.',color='#CAD4DF',fontsize=11)
    return save(fig,out/'F_sidechain_contact_environment.png')


def make_atom_panels(root,record,with_hb=False):
    config=load_configuration(Path(root)/'config.json');h,w,s,q,trans=projected_structures(config,root)
    sites=[config['variant']['human_residue'],s['mapped_model_residue']]
    proteins=[h,w];colors=['#26E6FF','#F3E329'];titles=[f'Human {config["human"]["gene"]} N{sites[0]}',f'{config["model"]["label_prefix"]} {config["model"]["gene"]} N{sites[1]}']
    fig,axes=plt.subplots(1,2,figsize=(17,7));fig.patch.set_facecolor('#101820')
    per=[]
    for i,(ax,p,site) in enumerate(zip(axes,proteins,sites)):
        ax.set_facecolor('#101820');r=p['residues'][site-1]
        center=r['CA'].coord if i==0 else trans([r['CA'].coord])[0]
        def xy(atom):
            xyz=atom.coord if i==0 else trans([atom.coord])[0]
            return (xyz-center)@q[:2].T
        coords={name:xy(r[name]) for name in ('N','CA','C','CB','CG','OD1','ND2')}
        per.extend(coords.values())
        for a,b in [('N','CA'),('CA','C'),('CA','CB'),('CB','CG'),('CG','OD1'),('CG','ND2')]:
            ax.plot([coords[a][0],coords[b][0]],[coords[a][1],coords[b][1]],color=colors[i],linewidth=3,zorder=2)
        for name,point in coords.items():
            draw_atom(ax,point,colors[i],150 if name in ('OD1','ND2') else 105)
            ax.annotate(name,point,xytext=(6,7),textcoords='offset points',color='white',fontsize=10)
        if with_hb:
            for index,b in enumerate(record['human' if i==0 else 'worm']['hydrogen_bond_candidates']):
                partner=p['residues'][b['partner_residue']-1][b['partner_atom']]
                pt=xy(partner);start=coords[b['target_atom']]
                ax.plot([start[0],pt[0]],[start[1],pt[1]],color='white',linestyle='--',linewidth=1.7,zorder=1)
                draw_atom(ax,pt,'#E7EDF1',105)
                offset=(9,13 if index%2==0 else -17)
                ax.annotate(f"{b['partner_aa']}{b['partner_residue']} {b['partner_atom']}\n{b['heavy_atom_distance_A']:.2f} Å",pt,
                    xytext=offset,textcoords='offset points',color='white',fontsize=10)
        ax.set_title(titles[i],color=colors[i],fontsize=17,pad=18)
        ax.set_aspect('equal');ax.set_xticks([]);ax.set_yticks([])
        for spine in ax.spines.values():spine.set_color('#546674')
    # Same coordinate scale and camera projection for direct side-by-side comparison.
    for ax in axes:
        if with_hb:ax.set_xlim(-6.3,9.7);ax.set_ylim(-6.3,6.3)
        else:ax.set_xlim(-3.6,3.6);ax.set_ylim(-3.6,3.6)
    title='G  Predicted wild-type hydrogen-bond candidates' if with_hb else 'D  Aligned wild-type asparagine side chains'
    fig.suptitle(title,color='white',fontsize=20,y=.98)
    fig.subplots_adjust(top=.82,bottom=.12,wspace=.15)
    fig.text(.5,.03,'Dashed lines: heavy-atom geometry candidates; hydrogen positions and experimental bonding are unverified.' if with_hb else
        'Identical camera orientation and scale; worm coordinates use the validated local backbone transform.',
        ha='center',color='#CAD4DF',fontsize=11)
    name='G_predicted_hydrogen_bond_candidates.png' if with_hb else 'D_asparagine_sidechain_superposition.png'
    return save(fig,Path(root)/'figures'/name)


def make_sequence_figure(root):
    root=Path(root);line=(root/'analysis/local_sequence_alignment.txt').read_text()
    fig,ax=plt.subplots(figsize=(15,6.2));fig.patch.set_facecolor('#101820');ax.set_facecolor('#101820')
    ax.axis('off');ax.text(.02,.85,'E  Local sequence alignment: human N299 ↔ worm N296',color='white',fontsize=18,transform=ax.transAxes)
    ax.text(.02,.5,line,color='white',fontsize=11,fontfamily='monospace',va='center',transform=ax.transAxes)
    ax.text(.02,.1,'Sequence correspondence refers to wild-type asparagine; N299S / N296S are variant labels.',color='#CAD4DF',fontsize=11,transform=ax.transAxes)
    return save(fig,root/'figures/E_local_sequence_alignment.png')
