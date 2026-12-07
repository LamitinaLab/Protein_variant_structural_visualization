"""Strict, safe YAML front end for the existing schema-1 scientific pipeline."""
from __future__ import annotations

import copy
import difflib
import hashlib
import json
import re
import shutil
from pathlib import Path

import yaml

from src.archive_utils import identifier, initialize_run
from src.run_config import configuration_template, load_configuration, save_configuration, validate_for_analysis

AMINO=set('ACDEFGHIKLMNPQRSTVWY')
VARIANT=re.compile(r'^([ACDEFGHIKLMNPQRSTVWY])([1-9][0-9]*)([ACDEFGHIKLMNPQRSTVWY]|del)$')
SITE=re.compile(r'^([ACDEFGHIKLMNPQRSTVWY])([1-9][0-9]*)$')
TOP={'human','model','worm','variants','numbering','project','sites','visualization','sequence','structural',
     'rendering','animation','experimental_pdbs','interface_analysis'}
PERSON={'gene','uniprot','name','label','species','display_name'}
PROJECT={'run_id','name','output_directory'}
SITE_KEYS={'precursor_residue','reference_sequence','model_residue','model_reference','model_variants',
           'worm_residue','worm_reference','worm_variants',
           'domains','historical_aliases','mature_aliases','alignment'}
VISUAL={'mode','sites','alignment'}
SEQUENCE={'matrix','gap_open','gap_extend','matrices','gap_settings'}
STRUCTURAL={'min_plddt','outlier_distance','max_iterations','local_windows','local_guard','local_atoms',
            'exclude_independent_candidate','independent_alignment','local_min_residues','local_min_atoms',
            'local_min_flank_residues','local_min_retention'}
RENDERING={'protein_colors','highlight_colors','background','atom_radius','ca_radius','stick_radius',
           'helix_width','strand_width'}
ANIMATION={'movie_type','simplified_phases','detailed_phases','resolution','fps','preview_resolution',
           'preview_fps','crf','rotation_speed','initial_size_gain'}

def _display_name(species):
    """Return a concise label while retaining the configured scientific species."""
    names={'caenorhabditis elegans':'C. elegans','mus musculus':'Mouse','rattus norvegicus':'Rat',
           'danio rerio':'Zebrafish','drosophila melanogaster':'Drosophila'}
    return names.get(species.strip().lower(),species)


class StrictLoader(yaml.SafeLoader):
    pass


def _unique_mapping(loader,node):
    pairs=loader.construct_pairs(node,deep=True);result={}
    for key,value in pairs:
        if key in result:raise ValueError(f'Duplicate YAML key: {key!r}')
        result[key]=value
    return result


StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,_unique_mapping)


def _read(path):
    value=yaml.load(Path(path).read_text(encoding='utf-8-sig'),Loader=StrictLoader)
    if not isinstance(value,dict):raise ValueError(f'{path}: top-level YAML must be a mapping.')
    return value


def _keys(value,allowed,where):
    if not isinstance(value,dict):raise ValueError(f'{where} must be a mapping.')
    unknown=set(value)-allowed
    if unknown:
        key=sorted(unknown)[0];suggestion=difflib.get_close_matches(str(key),sorted(allowed),n=1)
        raise ValueError(f'Unknown setting {where}.{key}.'+(f' Did you mean {suggestion[0]}?' if suggestion else ''))


def _variant(value,where='variants'):
    if not isinstance(value,str) or not (match:=VARIANT.fullmatch(value)):
        raise ValueError(f'{where}: use one-letter missense (R378C) or single-residue deletion (V642del).')
    aa,position,alternate=match.groups();position=int(position)
    if alternate==aa:raise ValueError(f'{where}: alternate amino acid equals reference in {value}.')
    return dict(notation=value,reference=aa,position=position,alternate=None if alternate=='del' else alternate,
                type='deletion' if alternate=='del' else 'missense')


def _bounds(value,where):
    if 'worm' in value and 'model' not in value:value['model']=value.pop('worm')
    _keys(value,{'human','model'},where)
    if set(value)!={'human','model'}:raise ValueError(f'{where} requires human and model bounds.')
    for side,bounds in value.items():
        if not isinstance(bounds,list) or len(bounds)!=2 or any(not isinstance(x,int) or x<1 for x in bounds) or bounds[0]>bounds[1]:
            raise ValueError(f'{where}.{side} must be [positive_start, positive_end].')


def _merge(defaults,overrides):
    merged=copy.deepcopy(defaults)
    for key,value in overrides.items():
        if isinstance(value,dict) and isinstance(merged.get(key),dict):merged[key]=_merge(merged[key],value)
        else:merged[key]=copy.deepcopy(value)
    return merged


def _validate_preferences(settings):
    sequence=settings['sequence'];structure=settings['structural'];render=settings['rendering'];animation=settings['animation']
    if not isinstance(sequence['matrix'],str) or not isinstance(sequence['matrices'],list) or not sequence['matrices']:
        raise ValueError('sequence.matrix and sequence.matrices must name substitution matrices.')
    if any(not isinstance(sequence[key],(int,float)) for key in ('gap_open','gap_extend')):
        raise ValueError('sequence.gap_open and sequence.gap_extend must be numeric scores.')
    if not isinstance(sequence['gap_settings'],list) or any(not isinstance(pair,list) or len(pair)!=2 or
        any(not isinstance(value,(int,float)) for value in pair) for pair in sequence['gap_settings']):
        raise ValueError('sequence.gap_settings must be a list of [open, extend] score pairs.')
    if not isinstance(structure['local_windows'],list) or not structure['local_windows'] or any(
        not isinstance(n,int) or n<1 for n in structure['local_windows']):
        raise ValueError('structural.local_windows must contain positive residue counts.')
    if not isinstance(structure['local_atoms'],list) or not structure['local_atoms'] or any(
        atom not in ('N','CA','C','O') for atom in structure['local_atoms']):
        raise ValueError('structural.local_atoms must use N, CA, C, or O.')
    for key in ('local_min_residues','local_min_atoms','local_min_flank_residues'):
        if not isinstance(structure[key],int) or structure[key]<1:raise ValueError(f'structural.{key} must be a positive integer.')
    if not isinstance(structure['local_min_retention'],(int,float)) or not 0<structure['local_min_retention']<=1:
        raise ValueError('structural.local_min_retention must be in (0, 1].')
    for key in ('protein_colors','highlight_colors'):
        colors=render[key]
        if not isinstance(colors,list) or len(colors)!=2 or any(not isinstance(color,str) or
            not re.fullmatch(r'#[0-9A-Fa-f]{6}',color) for color in colors):
            raise ValueError(f'rendering.{key} must contain exactly two #RRGGBB colors.')
    if not isinstance(render['background'],str) or not re.fullmatch(r'#[0-9A-Fa-f]{6}',render['background']):
        raise ValueError('rendering.background must be a #RRGGBB color.')
    for key in ('resolution','preview_resolution'):
        size=animation[key]
        if not isinstance(size,list) or len(size)!=2 or any(not isinstance(n,int) or n<2 or n%2 for n in size):
            raise ValueError(f'animation.{key} must be two positive even pixel dimensions.')
    for key in ('fps','preview_fps'):
        if not isinstance(animation[key],int) or animation[key]<1:
            raise ValueError(f'animation.{key} must be a positive integer.')
    if animation['movie_type'] not in ('simplified','detailed'):
        raise ValueError('animation.movie_type must be simplified or detailed.')


def resolve_yaml(path,defaults_path=None,workspace=None):
    """Return the full pipeline config, user summary, and immutable YAML bytes."""
    path=Path(path).expanduser().resolve()
    defaults_path=Path(defaults_path or Path(__file__).resolve().parents[1]/'configs/defaults.yaml').resolve()
    raw=_read(path);defaults=_read(defaults_path)
    _keys(raw,TOP,'project YAML')
    if 'model' in raw and 'worm' in raw:
        if raw['model'] != raw['worm']:
            raise ValueError('Conflicting model and legacy worm sections; specify only model.')
        raw.pop('worm')
    elif 'worm' in raw:
        raw['model']=raw.pop('worm')
    if 'model' not in raw:
        raise ValueError('Missing required model identifiers (legacy worm is accepted as an alias).')
    _keys(defaults,{'schema_version','sequence','structural','rendering','animation','visualization'},'defaults')
    if defaults.get('schema_version')!=2:raise ValueError('defaults.yaml schema_version must be 2.')
    for key,allowed in [('sequence',SEQUENCE),('structural',STRUCTURAL),('rendering',RENDERING),
                        ('animation',ANIMATION),('visualization',VISUAL)]:
        _keys(defaults[key],allowed,f'defaults.{key}')
        if key in raw:_keys(raw[key],allowed,key)
    for key in ('human','model'):
        if key not in raw:raise ValueError(f'Missing required {key} identifiers.')
        _keys(raw[key],PERSON,key)
        for field in ('gene','uniprot'):
            if not isinstance(raw[key].get(field),str) or not raw[key][field].strip():
                raise ValueError(f'Missing required {key}.{field}.')
            if raw[key][field].startswith('YOUR_'):
                raise ValueError(f'Replace template placeholder {key}.{field} before creating a run.')
    if not isinstance(raw['model'].get('species','Caenorhabditis elegans'),str) or not raw['model'].get('species','Caenorhabditis elegans').strip():
        raise ValueError('model.species must be a nonempty string.')
    if 'variants' not in raw or not isinstance(raw['variants'],list) or not raw['variants']:
        raise ValueError('variants must be a nonempty YAML list.')
    variants=[_variant(item,f'variants[{i}]') for i,item in enumerate(raw['variants'])]
    if len({v['notation'] for v in variants})!=len(variants):raise ValueError('Duplicate variant notation in variants.')
    if raw.get('numbering') not in ('precursor','mature'):
        raise ValueError('numbering must be precursor or mature.')
    if 'project' in raw:_keys(raw['project'],PROJECT,'project')
    if 'sites' in raw:_keys(raw['sites'],set(raw['sites']),'sites')
    if 'experimental_pdbs' in raw and not isinstance(raw['experimental_pdbs'],list):
        raise ValueError('experimental_pdbs must be a list.')
    if 'interface_analysis' in raw and not isinstance(raw['interface_analysis'],bool):
        raise ValueError('interface_analysis must be true or false.')
    grouped={}
    for variant in variants:
        key=f'{variant["reference"]}{variant["position"]}'
        grouped.setdefault(key,[]).append(variant)
    for key,settings in raw.get('sites',{}).items():
        if key not in grouped:raise ValueError(f'sites.{key} has no matching variant reference site.')
        _keys(settings,SITE_KEYS,f'sites.{key}')
        for new,old in (('model_residue','worm_residue'),('model_reference','worm_reference'),('model_variants','worm_variants')):
            if new in settings and old in settings and settings[new]!=settings[old]:
                raise ValueError(f'sites.{key}.{new} conflicts with legacy {old}.')
            if old in settings and new not in settings: settings[new]=settings[old]
        if settings.get('domains'):_bounds(settings['domains'],f'sites.{key}.domains')
        if settings.get('alignment') not in (None,'global','local'):
            raise ValueError(f'sites.{key}.alignment must be global or local.')
        for alias_name in ('historical_aliases','mature_aliases'):
            aliases=settings.get(alias_name,[])
            if not isinstance(aliases,list) or any(not isinstance(alias,str) or not VARIANT.fullmatch(alias) for alias in aliases):
                raise ValueError(f'sites.{key}.{alias_name} must be a list of variant notations.')
    for key,items in grouped.items():
        if len({v['alternate'] for v in items})!=len(items):raise ValueError(f'{key}: duplicate alternate amino acid.')
        if sum(v['type']=='deletion' for v in items)>1:
            raise ValueError(f'{key}: single-residue deletion should be listed once.')
    effective=_merge(defaults,{k:raw[k] for k in ('sequence','structural','rendering','animation','visualization') if k in raw})
    _validate_preferences(effective)
    visual=effective['visualization']
    if visual['mode'] not in ('auto','single','simultaneous','sequential'):
        raise ValueError('visualization.mode must be auto, single, simultaneous, or sequential.')
    if visual['alignment'] not in ('auto','global','local','approved_local'):
        raise ValueError('visualization.alignment must be auto, global, local, or approved_local.')
    requested=visual['sites']
    if requested=='all':selected_keys=list(grouped)
    elif isinstance(requested,list) and requested and all(isinstance(x,str) and x in grouped for x in requested):
        selected_keys=list(dict.fromkeys(requested))
    else:raise ValueError('visualization.sites must be all or a nonempty list of analyzed site labels.')
    mode=visual['mode'] if visual['mode']!='auto' else ('single' if len(selected_keys)==1 else 'sequential')
    if mode=='single' and len(selected_keys)!=1:raise ValueError('single mode requires exactly one selected site.')
    if mode in ('simultaneous','sequential') and len(selected_keys)<2:
        raise ValueError(f'{mode} mode requires at least two selected sites.')
    if effective['animation']['movie_type']=='detailed' and mode!='single':
        raise ValueError('Detailed methodology movies currently require a single selected site.')
    alignment=visual['alignment'] if visual['alignment']!='auto' else ('local' if mode=='single' else 'global')
    if mode=='simultaneous' and alignment!='global':
        raise ValueError('Simultaneous multisite views require one shared global transformation.')
    if alignment=='approved_local' and mode!='sequential':
        raise ValueError('approved_local requires sequential mode.')
    if mode=='sequential' and alignment=='local' and any(raw.get('sites',{}).get(x,{}).get('alignment')!='local' for x in selected_keys):
        raise ValueError('Sequential local views require explicit sites.<site>.alignment: local for every selected site.')
    project=raw.get('project',{})
    gene=raw['human']['gene']
    ordered=sorted(variants,key=lambda v:(v['position'],v['notation']))
    automatic_id='_'.join([re.sub(r'[^A-Za-z0-9]+','',gene).upper()]+[v['notation'] for v in ordered])
    if len(automatic_id)>80:
        digest=hashlib.sha256(','.join(v['notation'] for v in ordered).encode()).hexdigest()[:12]
        automatic_id='_'.join([re.sub(r'[^A-Za-z0-9]+','',gene).upper()]+[v['notation'] for v in ordered[:3]]+[digest])
    run_id=project.get('run_id') or automatic_id
    identifier(run_id)
    workspace=Path(workspace or Path(__file__).resolve().parents[1]).resolve()
    output=project.get('output_directory') or str(workspace/'runs'/run_id)
    output=Path(output).expanduser()
    if not output.is_absolute():output=workspace/output
    output=output.resolve()
    config=configuration_template();config['run_id']=run_id
    config['run_name']=project.get('name') or f'{gene}: '+', '.join(v['notation'] for v in ordered)
    config['output_directory']=str(output)
    config['human'].update(name=raw['human'].get('name') or f'Human {gene}',gene=gene,
        accession=raw['human']['uniprot'],species='Homo sapiens',label_prefix=raw['human'].get('label') or 'Human')
    model=raw['model']; model_species=model.get('species','Caenorhabditis elegans')
    model_label=model.get('display_name') or model.get('label') or _display_name(model_species)
    config['model'].update(name=model.get('name') or f'{model_label} {model["gene"]}',
        gene=model['gene'],accession=model['uniprot'],species=model_species,
        label_prefix=model_label)
    for field in ('sequence','structural','rendering'):
        config[field].update(effective[field])
    config['animation'].update(effective['animation'])
    config['animation']['alignment_for_simplified']=alignment
    descriptors=[];source_numbering=raw['numbering']
    for key,items in grouped.items():
        settings=raw.get('sites',{}).get(key,{})
        reported=items[0]['position'];reference=items[0]['reference']
        if source_numbering=='mature':
            precursor=settings.get('precursor_residue')
            if not isinstance(precursor,int) or precursor<1 or not settings.get('reference_sequence'):
                raise ValueError(f'sites.{key} requires precursor_residue and reference_sequence for mature numbering.')
            source=Path(settings['reference_sequence']).expanduser()
            if not source.is_absolute():source=path.parent/source
            source=source.resolve()
            if not source.is_file() or source.suffix.lower() not in ('.fa','.fasta','.faa'):
                raise ValueError(f'sites.{key}.reference_sequence must be an existing FASTA file: {source}')
        else:
            precursor=reported
            if settings.get('precursor_residue') not in (None,reported):
                raise ValueError(f'sites.{key}.precursor_residue conflicts with precursor numbering.')
            if settings.get('reference_sequence'):
                raise ValueError(f'sites.{key}.reference_sequence is only used with mature numbering.')
        model_residue=settings.get('model_residue');model_ref=settings.get('model_reference')
        if model_residue is not None and (not isinstance(model_residue,int) or model_residue<1):
            raise ValueError(f'sites.{key}.model_residue must be positive.')
        if model_ref is not None and (model_ref not in AMINO or model_residue is None):
            raise ValueError(f'sites.{key}.model_reference requires a valid model_residue.')
        model_variants=settings.get('model_variants',[])
        if not isinstance(model_variants,list):raise ValueError(f'sites.{key}.model_variants must be a list.')
        parsed_model=[_variant(x,f'sites.{key}.model_variants') for x in model_variants]
        if parsed_model and (model_residue is None or len(parsed_model)!=len(items)):
            raise ValueError(f'sites.{key}.model_variants must match every human variant and require model_residue.')
        for i,variant in enumerate(parsed_model):
            if variant['position']!=model_residue or variant['reference']!=model_ref:
                raise ValueError(f'sites.{key}.model_variants conflicts with model_residue/model_reference.')
            if variant['type']!=items[i]['type']:
                raise ValueError(f'sites.{key}.model_variants[{i}] has a different variant type from the paired human variant.')
        substitutions=[]
        for i,variant in enumerate(items):
            if variant['type']=='missense':
                model_alt=parsed_model[i]['alternate'] if parsed_model else None
                substitutions.append(dict(human_alt=variant['alternate'],model_alt=model_alt,
                    human_variant=variant['notation'],model_variant=parsed_model[i]['notation'] if parsed_model else None))
        descriptor=dict(human_residue=precursor,expected_human_aa=reference,
            model_candidate_residue=model_residue,expected_model_aa=model_ref,
            type=items[0]['type'] if len({v['type'] for v in items})==1 else 'mixed',
            substitutions=substitutions,reported_residue=reported,numbering_convention=source_numbering,
            variant_notations=[v['notation'] for v in items],independent_variants=True,
            deletion_notations=[v['notation'] for v in items if v['type']=='deletion'],
            model_variant_notations=[v['notation'] for v in parsed_model],
            model_deletion_notations=[v['notation'] for v in parsed_model if v['type']=='deletion'],
            historical_aliases=settings.get('historical_aliases',[]),mature_aliases=settings.get('mature_aliases',[]),
            reference_sequence=str(source) if source_numbering=='mature' else None)
        if settings.get('domains'):descriptor['domains']={'human':settings['domains']['human'],
            'model':settings['domains']['model']}
        descriptors.append(descriptor)
    if len({d['human_residue'] for d in descriptors})!=len(descriptors):
        raise ValueError('Two reported sites map to the same precursor residue; group alternatives at one site.')
    config['variant']=descriptors[0]
    config['variants']=descriptors
    config['presentation_site']=next(d['human_residue'] for key in selected_keys for d in descriptors
        if d['reported_residue']==grouped[key][0]['position'] and d['expected_human_aa']==grouped[key][0]['reference'])
    config['optional_extensions']=dict(experimental_pdbs=raw.get('experimental_pdbs',[]),
        interface_analysis=raw.get('interface_analysis',False))
    config['visualization']=dict(mode=mode,selected_sites=[next(d['human_residue'] for d in descriptors
        if d['reported_residue']==grouped[key][0]['position'] and d['expected_human_aa']==grouped[key][0]['reference']) for key in selected_keys],
        alignment=alignment,site_alignments={key:raw.get('sites',{}).get(key,{}).get('alignment') for key in grouped},
        analyzed_sites=[d['human_residue'] for d in descriptors])
    config['yaml_schema']=2
    config['source_yaml_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    config['defaults_yaml_sha256']=hashlib.sha256(defaults_path.read_bytes()).hexdigest()
    validate_for_analysis(config)
    summary=dict(run_id=run_id,run_directory=str(output),human=config['human'],model=config['model'],
        variants=[v['notation'] for v in ordered],grouped_sites=[dict(reference=d['expected_human_aa'],
            precursor_residue=d['human_residue'],reported_residue=d['reported_residue'],
            alternatives=d['variant_notations']) for d in descriptors],
        visualization=config['visualization'],experimental_pdbs=raw.get('experimental_pdbs',[]))
    return output,config,summary,path,defaults_path


def prepare_yaml_run(path,defaults_path=None,workspace=None):
    root,config,summary,source,defaults=resolve_yaml(path,defaults_path,workspace)
    if (root/'config.json').exists():
        saved=load_configuration(root/'config.json')
        if saved.get('source_yaml_sha256')!=config['source_yaml_sha256']:
            raise FileExistsError(f'{root} already contains a run from different project YAML. No files were changed.')
        if saved.get('defaults_yaml_sha256')!=config['defaults_yaml_sha256']:
            print('Global defaults changed; resuming the frozen defaults snapshot from this run.')
        summary['visualization']=saved.get('visualization',summary['visualization'])
        print(f'Resuming {saved["run_id"]}: {root}')
        return root,saved,summary
    sources={str(s['reference_sequence']) for s in config['variants'] if s.get('reference_sequence')}
    if sources:
        refs=root/'reference_sequences'
        for index,source in enumerate(sorted(sources),1):
            target=refs/f'mature_{index:02d}.fasta'
            for site in config['variants']:
                if site.get('reference_sequence')==source:site['reference_sequence']=str(target)
        config['variant']=config['variants'][0]
    initialize_run(root,config['run_id'],config)
    if sources:
        refs.mkdir(exist_ok=True)
        for index,source in enumerate(sorted(sources),1):shutil.copy2(source,refs/f'mature_{index:02d}.fasta')
    (root/'project.yaml').write_bytes(source.read_bytes())
    (root/'defaults.yaml').write_bytes(defaults.read_bytes())
    (root/'resolved_config.yaml').write_text(yaml.safe_dump(config,sort_keys=False,allow_unicode=True),encoding='utf-8')
    (root/'decisions.json').write_text(json.dumps(dict(schema_version=1,analyzed_sites=config['visualization']['analyzed_sites'],
        selected_sites=config['visualization']['selected_sites'],movie_mode=config['visualization']['mode'],
        alignment=config['visualization']['alignment'],site_correspondence_approvals={},
        scientific_review_approved=False,preview_review_approved=False),indent=2),encoding='utf-8')
    registry=[dict(path=name,role='scientific_analysis',reason='Original and resolved project configuration')
              for name in ('project.yaml','defaults.yaml','resolved_config.yaml','decisions.json')]
    registry.extend(dict(path=f'reference_sequences/mature_{index:02d}.fasta',role='scientific_analysis',
        reason='Source sequence for mature-to-precursor numbering verification') for index,_ in enumerate(sorted(sources),1))
    (root/'archive_payload.json').write_text(json.dumps(registry,indent=2),encoding='utf-8')
    print(f'Created {config["run_id"]}: {root}')
    return root,config,summary
