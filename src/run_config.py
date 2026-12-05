"""Portable JSON configuration. No ortholog, variant or domain assumptions."""
import json
from pathlib import Path
from copy import deepcopy


def configuration_template():
    return dict(schema_version=1,run_id=None,run_name=None,analysis_date=None,
        human=dict(name=None,gene=None,accession=None,species=None,label_prefix='Human',local_structure=None),
        model=dict(name=None,gene=None,accession=None,species=None,label_prefix='Model organism',local_structure=None),
        variant=dict(human_residue=None,expected_human_aa=None,model_candidate_residue=None,expected_model_aa=None,
                     type='deletion',substitutions=[]),
        sequence=dict(matrix='BLOSUM62',gap_open=-10.,gap_extend=-.5,matrices=['BLOSUM45','BLOSUM62','BLOSUM80'],
                      gap_settings=[[-8,-.5],[-10,-.5],[-11,-1],[-12,-1],[-14,-1],[-16,-2]]),
        structural=dict(min_plddt=70.,outlier_distance=3.,max_iterations=20,domains=None,local_windows=[5,10,15,20],
                        local_guard=2,local_atoms=['N','CA','C'],exclude_independent_candidate=True,independent_alignment=True,
                        local_min_residues=6,local_min_atoms=18,local_min_flank_residues=2,local_min_retention=.5),
        rendering=dict(protein_colors=['#387FD9','#E58B35'],highlight_colors=['#26E6FF','#F3E329'],background='#101820',
                       atom_radius=.23,ca_radius=.34,stick_radius=.095,helix_width=1.8,strand_width=1.5),
        animation=dict(movie_type='simplified',simplified_phases=[5,4,4,4,5],detailed_phases=[7,5,5,5,5,3],
                       resolution=[1920,1080],fps=30,rotation_speed=12.,initial_size_gain=1.2,
                       alignment_for_simplified='local',render_preview=False,render_final=False,generate_figures=False),
        output_directory='.',required_files=[],approved_movies=[],final_figures=[])


def save_configuration(path,config):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(config,indent=2),encoding='utf-8')


def load_configuration(path):
    config=json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if config.get('schema_version')!=1:raise ValueError('Unsupported configuration schema.')
    return config


def validate_for_analysis(config):
    missing=[]
    for side in ('human','model'):
        missing += [f'{side}.{key}' for key in ('name','gene','accession','species') if not config[side].get(key)]
    sites = config.get('variants') if config.get('variants') is not None else [config['variant']]
    if not sites:missing.append('variants (at least one site)')
    for index, site in enumerate(sites):
        prefix = f'variants[{index}]' if config.get('variants') is not None else 'variant'
        missing += [f'{prefix}.{k}' for k in ('human_residue','expected_human_aa') if not site.get(k)]
    if missing:raise ValueError('Complete the configuration before analysis: '+', '.join(missing))
    positions=[int(site['human_residue']) for site in sites]
    if min(positions)<1:raise ValueError('Residue numbering must start at one.')
    if len(positions)!=len(set(positions)):raise ValueError('Duplicate human sites in configuration.')
    for site in sites:site_substitutions(site)
    return True


def analysis_sites(config):
    """Normalize legacy single-site and new multi-site configurations."""
    validate_for_analysis(config)
    return config.get('variants') if config.get('variants') is not None else [config['variant']]


def site_substitutions(site):
    """Normalize several alternate amino acids at one physical reference site.

    This metadata does not create additional structural analysis targets.
    The legacy `alternate_human_aa` remains readable for old runs.
    """
    rows=site.get('substitutions')
    if rows is None:
        old=site.get('alternate_human_aa')
        rows=[dict(human_alt=old)] if old else []
    if not isinstance(rows,list):raise ValueError('substitutions must be a list.')
    seen=set();normalized=[]
    for item in rows:
        if not isinstance(item,dict):raise ValueError('Each substitution must be an object.')
        human_alt=item.get('human_alt');model_alt=item.get('model_alt')
        for name,aa in (('human_alt',human_alt),('model_alt',model_alt)):
            if aa is not None and (not isinstance(aa,str) or aa not in set('ACDEFGHIKLMNPQRSTVWY')):
                raise ValueError(f'{name} must be one standard uppercase amino-acid letter.')
        if not human_alt:raise ValueError('Each substitution requires human_alt.')
        if human_alt==site.get('expected_human_aa'):
            raise ValueError('Alternate amino acid equals the human reference.')
        if model_alt is not None and model_alt==site.get('expected_model_aa'):
            raise ValueError('Model alternate amino acid equals the model reference.')
        if human_alt in seen:raise ValueError('Duplicate alternate amino acid at one site.')
        seen.add(human_alt);normalized.append(item)
    return normalized
