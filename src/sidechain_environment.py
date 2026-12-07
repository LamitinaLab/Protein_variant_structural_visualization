"""Generic wild-type side-chain environment measurements from protein models."""
import numpy as np
from Bio.PDB import ShrakeRupley
from Bio.PDB.DSSP import residue_max_acc
from Bio.PDB.vectors import calc_dihedral
from src.rendering import secondary_structure


def angle(a,b,c):
    u=np.asarray(a)-np.asarray(b);v=np.asarray(c)-np.asarray(b)
    return float(np.degrees(np.arccos(np.clip(np.dot(u,v)/(np.linalg.norm(u)*np.linalg.norm(v)),-1,1))))


def phi_psi(residues,index):
    r=residues[index]
    phi=float(np.degrees(calc_dihedral(residues[index-1]['C'].get_vector(),r['N'].get_vector(),r['CA'].get_vector(),r['C'].get_vector()))) if index else None
    psi=float(np.degrees(calc_dihedral(r['N'].get_vector(),r['CA'].get_vector(),r['C'].get_vector(),residues[index+1]['N'].get_vector()))) if index+1<len(residues) else None
    return phi,psi


def is_donor(residue,atom):
    if atom=='N' and residue.resname!='PRO':return True
    return atom in {'ASN':{'ND2'},'GLN':{'NE2'},'ARG':{'NE','NH1','NH2'},'LYS':{'NZ'},
        'TRP':{'NE1'},'SER':{'OG'},'THR':{'OG1'},'TYR':{'OH'},'HIS':{'ND1','NE2'},
        'CYS':{'SG'}}.get(residue.resname,set())


def is_acceptor(residue,atom):
    if atom=='O':return True
    return atom in {'ASN':{'OD1'},'GLN':{'OE1'},'ASP':{'OD1','OD2'},'GLU':{'OE1','OE2'},
        'SER':{'OG'},'THR':{'OG1'},'TYR':{'OH'},'HIS':{'ND1','NE2'},
        'CYS':{'SG'}}.get(residue.resname,set())


def environment(protein,site,partner_site=None,window=10):
    """No explicit hydrogens: donor/acceptor proximity is a candidate, not proof."""
    residues=protein['residues'];index=site-1;target=residues[index]
    if target.resname!='ASN':raise ValueError('This comparison requires wild-type ASN at both sites.')
    ShrakeRupley(n_points=200,probe_radius=1.4).compute(protein['structure'][0],level='R')
    sse=secondary_structure(protein);side=[target[x] for x in ('CB','CG','OD1','ND2')]
    contacts=[];hb=[]
    for j,r in enumerate(residues):
        if j==index:continue
        atoms=[a for a in r if a.element not in ('H','D')]
        pairs=[(float(np.linalg.norm(a.coord-b.coord)),a,b) for a in side for b in atoms]
        distance,a,b=min(pairs,key=lambda x:x[0])
        if distance<=5:
            contacts.append(dict(residue=j+1,aa=protein['sequence'][j],resname=r.resname,
                minimum_distance_A=distance,target_atom=a.name,partner_atom=b.name,
                within_4_A=distance<=4,backbone_contact=b.name in ('N','CA','C','O')))
        for t in (target['OD1'],target['ND2']):
            for atom in atoms:
                d=float(np.linalg.norm(t.coord-atom.coord))
                if d>3.5 or d<2.4:continue
                role=('acceptor' if t.name=='OD1' else 'donor')
                if role=='acceptor' and not is_donor(r,atom.name):continue
                if role=='donor' and not is_acceptor(r,atom.name):continue
                theta=angle(target['CG'].coord,t.coord,atom.coord)
                if theta<90:continue
                hb.append(dict(target_atom=t.name,target_role=role,partner_residue=j+1,
                    partner_aa=protein['sequence'][j],partner_atom=atom.name,
                    partner_group='backbone' if atom.name in ('N','O') else 'side_chain',
                    heavy_atom_distance_A=d,asn_CG_hetero_partner_angle_deg=theta,
                    qualification='heavy-atom donor/acceptor candidate; H position and partner angle unverified'))
    contacts.sort(key=lambda x:x['minimum_distance_A']);hb.sort(key=lambda x:x['heavy_atom_distance_A'])
    p=target['CA'].coord;q=target['CB'].coord;r=target['CG'].coord
    axis=np.asarray(target['OD1'].coord)-r
    return dict(accession=protein['accession'],site=site,aa=protein['sequence'][index],
        secondary_structure_PSEA=str(sse[index]),phi_deg=phi_psi(residues,index)[0],psi_deg=phi_psi(residues,index)[1],
        sasa_A2=float(target.sasa),relative_sasa=float(target.sasa/residue_max_acc['Wilke']['ASN']),
        max_asa_scale='Wilke/Tien ASN=195 A2; Shrake-Rupley 200 points, 1.4 A probe, whole monomer',
        sidechain_sasa_A2=float(sum(a.sasa for a in side)),contacts_4_A=[x for x in contacts if x['within_4_A']],
        contacts_5_A=contacts,hydrogen_bond_candidates=hb,
        sidechain_coordinates={a.name:a.coord.astype(float).tolist() for a in side})


def residue_environment(protein, site):
    """Wild-type side-chain contacts for any standard amino acid.

    Hydrogen bonds and salt bridges are distance/chemistry candidates only;
    protonation, hydrogens and partner geometry are not established.

    Glycine is the defined exception: it has no heavy side-chain atoms.  Its
    neighborhood is therefore measured from all of its backbone heavy atoms
    (N, CA, C and O), explicitly labeled as a backbone reference.  Side-chain
    measurements remain unavailable rather than being represented as zero.
    """
    residues=protein['residues'];target=residues[site-1]
    ShrakeRupley(n_points=200,probe_radius=1.4).compute(protein['structure'][0],level='R')
    side=[a for a in target if a.name not in ('N','CA','C','O') and a.element not in ('H','D')]
    is_glycine=target.resname=='GLY'
    if not side and not is_glycine:
        raise ValueError(f'No heavy side-chain atoms at residue {site}.')
    neighborhood_atoms=side if side else [target[name] for name in ('N','CA','C','O') if name in target]
    sse=secondary_structure(protein)
    contacts=[];hb=[];salt=[]
    arg_terminal={'NE':'CD','NH1':'CZ','NH2':'CZ'}
    for j,residue in enumerate(residues):
        if j==site-1:continue
        atoms=[a for a in residue if a.element not in ('H','D')]
        d,a,b=min(((float(np.linalg.norm(t.coord-p.coord)),t,p) for t in neighborhood_atoms for p in atoms),key=lambda row:row[0])
        if d<=5:
            contacts.append(dict(residue=j+1,aa=protein['sequence'][j],minimum_distance_A=d,
                target_atom=a.name,partner_atom=b.name,within_4_A=d<=4,
                partner_group='backbone' if b.name in ('N','CA','C','O') else 'side_chain'))
        for t in side:
            donor=is_donor(target,t.name);acceptor=is_acceptor(target,t.name)
            if not donor and not acceptor:continue
            for p in atoms:
                distance=float(np.linalg.norm(t.coord-p.coord))
                if not 2.4<=distance<=3.5:continue
                role='donor' if donor and is_acceptor(residue,p.name) else 'acceptor' if acceptor and is_donor(residue,p.name) else None
                if role is None:continue
                parent=arg_terminal.get(t.name)
                if parent and parent in target and angle(target[parent].coord,t.coord,p.coord)<90:continue
                hb.append(dict(target_atom=t.name,target_role=role,partner_residue=j+1,
                    partner_aa=protein['sequence'][j],partner_atom=p.name,
                    partner_group='backbone' if p.name in ('N','O') else 'side_chain',
                    heavy_atom_distance_A=distance,
                    qualification='Predicted heavy-atom candidate; hydrogen/protonation and full geometry unverified'))
                if target.resname=='ARG' and t.name in ('NE','NH1','NH2') and residue.resname in ('ASP','GLU') and p.name in ('OD1','OD2','OE1','OE2') and distance<=4:
                    salt.append(dict(target_atom=t.name,partner_residue=j+1,
                        partner_aa=protein['sequence'][j],partner_atom=p.name,
                        heavy_atom_distance_A=distance,
                        qualification='Predicted cation-anion proximity; protonation and environment unverified'))
    contacts.sort(key=lambda x:x['minimum_distance_A']);hb.sort(key=lambda x:x['heavy_atom_distance_A'])
    salt.sort(key=lambda x:x['heavy_atom_distance_A'])
    return dict(accession=protein['accession'],site=site,aa=protein['sequence'][site-1],
        secondary_structure_PSEA=str(sse[site-1]),
        phi_deg=phi_psi(residues,site-1)[0],psi_deg=phi_psi(residues,site-1)[1],
        sasa_A2=float(target.sasa),relative_sasa=float(target.sasa/residue_max_acc['Wilke'][target.resname]),
        sidechain_measurements_status='not_applicable' if is_glycine else 'available',
        neighborhood_reference='backbone heavy atoms (N, CA, C, O)' if is_glycine else 'heavy side-chain atoms',
        sidechain_sasa_A2=None if is_glycine else float(sum(a.sasa for a in side)),
        contacts_4_A=[x for x in contacts if x['within_4_A']],contacts_5_A=contacts,
        hydrogen_bond_candidates=hb,salt_bridge_candidates=salt,
        sidechain_coordinates=None if is_glycine else {a.name:a.coord.astype(float).tolist() for a in side},
        method='Shrake-Rupley 200 points, 1.4 A probe, isolated predicted monomer; Wilke maximum ASA')


def arginine_atom_separations(fixed_residue, mobile_residue, transform):
    """Compare equivalent wild-type arginine atoms after a rigid transform.

    NH1 and NH2 are exchangeable under guanidinium symmetry; report the
    minimum assignment and the unexchanged assignment separately.
    """
    if fixed_residue.resname!='ARG' or mobile_residue.resname!='ARG':
        raise ValueError('Both residues must be arginine.')
    matrix=np.asarray(transform,dtype=float)
    def distance(a,b):
        return float(np.linalg.norm(fixed_residue[a].coord-(matrix@np.r_[mobile_residue[b].coord,1])[:3]))
    core={name:distance(name,name) for name in ('CB','CG','CD','NE','CZ')}
    direct={'NH1':distance('NH1','NH1'),'NH2':distance('NH2','NH2')}
    swapped={'NH1':distance('NH1','NH2'),'NH2':distance('NH2','NH1')}
    return dict(core_A=core,guanidinium_assignment='swapped' if sum(swapped.values())<sum(direct.values()) else 'direct',
        terminal_N_distances_A=swapped if sum(swapped.values())<sum(direct.values()) else direct,
        direct_terminal_N_distances_A=direct)
