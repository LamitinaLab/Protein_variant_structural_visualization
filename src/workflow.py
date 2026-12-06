"""Notebook-facing orchestration for a new or resumed protein comparison.

Scientific calculations remain in pipeline/multisite. This module owns run
initialization, checkpoints, progress messages and output discovery only.
"""
from __future__ import annotations

import json
import shutil
import urllib.request
from pathlib import Path

from src.archive_utils import initialize_run, readiness
from src.pipeline import generate_figures, load_inputs, load_summary, render_movie, run_analysis
from src.multisite import run_multisite_analysis
from src.run_config import configuration_template, load_configuration, save_configuration, validate_for_analysis


def _sites(config):
    return config.get('variants') or [config['variant']]


def _archive_role(root,path,role,reason):
    root=Path(root);relative=Path(path).resolve().relative_to(root.resolve()).as_posix()
    registry_path=root/'archive_payload.json'
    registry=json.loads(registry_path.read_text()) if registry_path.exists() else []
    registry=[row for row in registry if row.get('path')!=relative]
    registry.append(dict(path=relative,role=role,reason=reason))
    registry_path.write_text(json.dumps(registry,indent=2),encoding='utf-8')


def build_configuration(project):
    """Translate one documented user input block into the existing schema."""
    required=('run_directory','run_id','run_name','human','model','target')
    missing=[key for key in required if not project.get(key)]
    if missing:raise ValueError('Complete the configuration cell: '+', '.join(missing))
    if project['run_id'] in ('CHANGE_ME','NEXT_RUN','EDIT_RUN_ID'):
        raise ValueError('Replace the example run_id with a unique project identifier.')
    config=configuration_template()
    config['run_id']=project['run_id'];config['run_name']=project['run_name']
    for side in ('human','model'):
        config[side].update(project[side])
    target=project['target'];numbering=target.get('numbering','precursor')
    if not isinstance(target.get('residue'),int) or target['residue']<1:
        raise ValueError('target.residue must be a positive, 1-based residue number in the reported convention.')
    if target.get('reference_aa') not in set('ACDEFGHIKLMNPQRSTVWY'):
        raise ValueError('target.reference_aa must be one standard uppercase amino-acid letter.')
    if numbering not in ('precursor','mature','historical','other'):
        raise ValueError('target.numbering must describe the reference convention.')
    if numbering=='precursor':position=target.get('residue')
    else:
        position=target.get('precursor_residue')
        if position is None:
            raise ValueError('For mature or historical numbering, supply target.precursor_residue verified by sequence alignment.')
    alternate=target.get('alternates',[])
    if isinstance(alternate,str):alternate=list(alternate)
    config['variant'].update(human_residue=position,expected_human_aa=target.get('reference_aa'),
        model_candidate_residue=target.get('model_residue_override'),
        expected_model_aa=target.get('expected_model_aa'),type=target.get('type','missense'),
        numbering_convention=numbering,reported_residue=target.get('residue'),
        substitutions=[dict(human_alt=aa,model_alt=target.get('model_alternates',{}).get(aa)) for aa in alternate])
    if project.get('domain_bounds'):
        config['structural']['domains']=project['domain_bounds']
    config['animation']['alignment_for_simplified']='local'
    config['optional_extensions']=dict(experimental_pdbs=project.get('experimental_pdbs',[]),
        interface_analysis=bool(project.get('interface_analysis',False)))
    prefs=project.get('rendering',{})
    for key in ('protein_colors','highlight_colors','background'):
        if key in prefs:config['rendering'][key]=prefs[key]
    for key in ('resolution','fps','movie_type'):
        if key in prefs:config['animation'][key]=prefs[key]
    validate_for_analysis(config)
    return config


def prepare_project(project):
    """Create a new run once; resume only the same protein/site thereafter."""
    root=Path(project['run_directory']).expanduser().resolve()
    config=build_configuration(project)
    existing=root/'config.json'
    if existing.exists():
        saved=load_configuration(existing)
        fields=('run_id','human','model')
        if any(saved[key]!=config[key] for key in fields):
            raise FileExistsError(f'{root} already belongs to another run. Choose a new run_directory; no files were changed.')
        old=saved['variant'];new=config['variant']
        for key in ('human_residue','expected_human_aa','model_candidate_residue','numbering_convention'):
            if old.get(key)!=new.get(key):
                raise FileExistsError(f'{root} has a different target ({key}). Choose a new run_directory; no files were changed.')
        if old.get('substitutions',[])!=new.get('substitutions',[]):
            raise FileExistsError(f'{root} has different alternate amino acids. Choose a new run_directory; no files were changed.')
        print(f'Resuming {saved["run_id"]}: {root}')
        return root,saved
    initialize_run(root,config['run_id'],config)
    print(f'Created {config["run_id"]}: {root}')
    return root,config


def retrieve_inputs(root,download_missing=True):
    root=Path(root);config=load_configuration(root/'config.json')
    print('Checking UniProt sequences and AlphaFold model records...')
    try:proteins=load_inputs(config,root,fetch=download_missing)
    except Exception as exc:
        raise RuntimeError('Input retrieval/validation failed. Check accessions, gene/species names, connectivity, and local_structure paths. '+str(exc)) from exc
    rows=[]
    for site in _sites(config):
        n=int(site['human_residue']);expected=site['expected_human_aa'];observed=proteins[0]['sequence'][n-1] if n<=len(proteins[0]['sequence']) else None
        if observed!=expected:
            raise ValueError(f'Human {expected}{n} conflicts with retrieved {config["human"]["accession"]}: position {n} is {observed or "out of range"}.')
        model_number=site.get('model_candidate_residue')
        if model_number is not None:
            model_aa=(proteins[1]['sequence'][model_number-1] if model_number<=len(proteins[1]['sequence']) else None)
            if model_aa is None or (site.get('expected_model_aa') and model_aa!=site['expected_model_aa']):
                raise ValueError(f'Model residue override {model_number} conflicts with retrieved {config["model"]["accession"]}: observed {model_aa or "out of range"}.')
        for side,bounds in (site.get('domains') or {}).items():
            protein=proteins[0 if side=='human' else 1]
            if bounds[1]>len(protein['sequence']):
                raise ValueError(f'{side} domain bound {bounds[1]} exceeds retrieved sequence length {len(protein["sequence"])}.')
        if site.get('numbering_convention')=='mature':
            _verify_mature_mapping(site,proteins[0]['sequence'])
    for side,protein in zip(('human','model'),proteins):
        rows.append(dict(side=side,accession=protein['accession'],length=len(protein['sequence']),
            model=protein['models'][0].get('entryId'),structure=str(root/'structures'/f'{protein["accession"]}.pdb')))
    print('Validated both wild-type sequences and structures:',rows)
    extras=_experimental_structures(root,config.get('optional_extensions',{}).get('experimental_pdbs',[]),download_missing)
    if extras:print('Validated optional experimental PDB inputs:',extras)
    return rows


def _verify_mature_mapping(site,precursor_sequence):
    from Bio import Align,SeqIO
    source=site.get('reference_sequence')
    if not source or not Path(source).is_file():
        raise ValueError(f'Mature numbering at {site["reported_residue"]} requires a readable reference_sequence FASTA.')
    records=list(SeqIO.parse(str(source),'fasta'))
    if len(records)!=1:raise ValueError(f'{source}: expected exactly one mature reference sequence.')
    mature=str(records[0].seq).upper();reported=site['reported_residue'];precursor=site['human_residue']
    if reported>len(mature) or mature[reported-1]!=site['expected_human_aa']:
        raise ValueError(f'Mature reference residue {reported} does not match {site["expected_human_aa"]}.')
    aligner=Align.PairwiseAligner(mode='global',match_score=2,mismatch_score=-3,open_gap_score=-8,extend_gap_score=-1)
    mappings=set();examined=0
    for alignment in aligner.align(mature,precursor_sequence):
        matches=alignment.indices[1,alignment.indices[0]==reported-1]
        mappings.add(int(matches[0])+1 if len(matches)==1 and matches[0]>=0 else None)
        examined+=1
        if examined>=1000:break
    if mappings!={precursor}:
        raise ValueError(f'Mature residue {reported} maps to precursor {sorted(str(x) for x in mappings)}, not configured {precursor}; verify reference sequence and numbering.')


def _experimental_structures(root,entries,download_missing):
    """Cache and parse optional PDB inputs, without inferring an interface."""
    if not entries:return []
    from Bio.PDB import MMCIFParser,PDBParser
    root=Path(root);records=[]
    for entry in entries:
        if isinstance(entry,dict):
            pdb_id=entry.get('pdb_id');local=entry.get('path')
        elif isinstance(entry,str) and len(entry)==4 and entry.isalnum():
            pdb_id=entry;local=None
        else:
            pdb_id=None;local=entry
        if bool(pdb_id)==bool(local):
            raise ValueError('Each experimental PDB entry must be a four-character PDB ID or one local path.')
        if pdb_id:
            pdb_id=str(pdb_id).upper()
            if len(pdb_id)!=4 or not pdb_id.isalnum():raise ValueError(f'Invalid PDB ID: {pdb_id}')
            target=root/'structures'/f'experimental_{pdb_id}.cif'
            if not target.exists():
                if not download_missing:raise FileNotFoundError(f'Cache {target} or set DOWNLOAD_MISSING=True.')
                with urllib.request.urlopen(f'https://files.rcsb.org/download/{pdb_id}.cif',timeout=90) as response:
                    target.write_bytes(response.read())
            source=pdb_id
        else:
            source=Path(local).expanduser().resolve()
            if not source.is_file() or source.suffix.lower() not in ('.cif','.pdb'):
                raise FileNotFoundError(f'Experimental structure must be an existing .cif or .pdb file: {source}')
            target=root/'structures'/f'experimental_{source.name}'
            if not target.exists():shutil.copy2(source,target)
            elif target.read_bytes()!=source.read_bytes():
                raise FileExistsError(f'Cached experimental structure differs: {target}')
            source=str(source)
        parser=MMCIFParser(QUIET=True) if target.suffix.lower()=='.cif' else PDBParser(QUIET=True)
        structure=parser.get_structure(str(source),str(target))
        models=list(structure);chains=sum(1 for model in models for _ in model)
        if not models or not chains:raise ValueError(f'No parseable models/chains in {target}')
        records.append(dict(source=str(source),cached_path=str(target),models=len(models),chains=chains))
    evidence=root/'analysis/experimental_pdb_inputs.json'
    evidence.parent.mkdir(parents=True,exist_ok=True)
    evidence.write_text(json.dumps(records,indent=2),encoding='utf-8')
    return records


def analyze(root,download_missing=True):
    root=Path(root);config=load_configuration(root/'config.json')
    summary_path=root/'analysis/summary.json'
    if summary_path.exists():
        from src.methodology import check_resume
        check_resume(load_summary(root))
        print(f'Analysis already exists: {summary_path}. Resuming without recomputation.')
        return load_summary(root)
    print('Running sequence correspondence, independent structural alignment, and target-excluded fits...')
    try:
        summary=run_multisite_analysis(config,root,fetch=download_missing)
    except Exception as exc:
        raise RuntimeError('Scientific analysis stopped. Review the numbered site, model residue, cached inputs, and analysis log before rerunning. '+str(exc)) from exc
    print(f'Analysis saved: {summary_path}')
    extension=config.get('optional_extensions',{})
    if extension.get('experimental_pdbs') or extension.get('interface_analysis'):
        print('Optional experimental PDB/interface extension inputs are recorded in config.json; '
              'the two-monomer core analysis does not execute a protein-specific interface extension.')
    return summary


def review_science(root,display_report=True):
    root=Path(root);summary_path=root/'analysis/summary.json'
    if not summary_path.exists():
        raise FileNotFoundError('Run section 3 (analysis) before scientific review.')
    summary=load_summary(root)
    sites=summary.get('sites')
    if sites and display_report:
        import pandas as pd
        from src.scientific_reporting import summary_markdown
        interpretations=root/'analysis/substitution_interpretation.csv'
        text=summary_markdown(summary,pd.read_csv(interpretations) if interpretations.is_file() else None)
        from IPython import get_ipython
        if get_ipython() is not None:
            from IPython.display import display,Markdown
            display(Markdown(text))
        else:print(text)
    elif not sites:
        s=summary
        print(f'Human {s["variant"]["expected_human_aa"]}{s["variant"]["human_residue"]} -> '
              f'model {s["mapped_model_aa"]}{s["mapped_model_residue"]}')
        print('Sequence sensitivity:',s['sequence_support_settings'],'/',s['tested_settings'],
              '| independent structural site:',s['independent']['model_at_human_site'] if s['independent'] else 'disabled')
    print('Review full evidence:',root/'analysis/summary.md')
    print('Choose the reviewed alignment in the preview section after approving each correspondence.')
    return summary


def _choose_alignment(root,choice):
    config=load_configuration(Path(root)/'config.json')
    current=config['animation'].get('alignment_for_simplified','local')
    if choice=='auto':choice=current
    if choice not in ('global','local'):
        raise ValueError('alignment must be auto, global, or local.')
    preview=Path(root)/'movies'/f'{config["run_id"]}_preview_{config["animation"]["movie_type"]}.mp4'
    if preview.is_file() and choice!=current:
        raise ValueError('This run already has a preview using another saved fit. Preserve it and use a new run/export name for a different alignment.')
    config['animation']['alignment_for_simplified']=choice
    save_configuration(Path(root)/'config.json',config)
    print(f'Selected {choice} structural transformation for the simplified movie.')
    return config


def figures_and_preview(root,scientific_review_approved=False,alignment='auto',make_figures=True,make_preview=True):
    if not scientific_review_approved:
        raise PermissionError('Review section 4 and set scientific_review_approved=True in the configuration cell before rendering.')
    root=Path(root);config=_choose_alignment(root,alignment);outputs={}
    if make_figures:
        existing=[root/p for p in config.get('final_figures',[])]
        if existing and all(p.is_file() for p in existing):
            print('Reusing existing figures:',root/'figures')
            outputs['figures']=[str(p) for p in existing]
        elif existing:
            raise FileNotFoundError('Some registered figures are missing. Review the run directory before regenerating; existing files were not overwritten.')
        else:
            print('Generating scientific figures...')
            outputs['figures']=[str(p) for p in generate_figures(config,root)]
    if make_preview:
        preview_path=root/'movies'/f'{config["run_id"]}_preview_{config["animation"]["movie_type"]}.mp4'
        if preview_path.is_file():
            from src.animation import validate_movie
            print('Reusing existing preview:',preview_path)
            duration=sum(config['animation']['simplified_phases'] if config['animation']['movie_type']=='simplified'
                else config['animation']['detailed_phases'])
            outputs['preview']=validate_movie(preview_path,(960,540),15,duration)
        else:
            print('Rendering low-resolution preview movie...')
            outputs['preview']=render_movie(config,root,preview=True,approved=True)
        _archive_role(root,preview_path,'preview_movie','Review asset excluded from the permanent archive')
        _archive_role(root,preview_path.with_suffix('.validation.json'),'preview_movie',
            'Preview validation sidecar excluded with its movie')
    print('Review outputs before full-resolution rendering:',root/'figures',root/'movies')
    return outputs


def final_movie(root,preview_review_approved=False):
    if not preview_review_approved:
        raise PermissionError('Review the preview, then set preview_review_approved=True in the configuration cell.')
    root=Path(root);config=load_configuration(root/'config.json')
    preview=root/'movies'/f'{config["run_id"]}_preview_{config["animation"]["movie_type"]}.mp4'
    if not preview.is_file():raise FileNotFoundError(f'Preview missing: {preview}. Run section 5 first.')
    final_path=root/'movies'/f'{config["run_id"]}_final_{config["animation"]["movie_type"]}.mp4'
    if final_path.is_file():
        from src.animation import validate_movie
        print('Reusing existing final movie:',final_path)
        duration=sum(config['animation']['simplified_phases'] if config['animation']['movie_type']=='simplified'
            else config['animation']['detailed_phases'])
        result=validate_movie(final_path,tuple(config['animation']['resolution']),config['animation']['fps'],duration)
    else:
        print('Rendering full-resolution H.264 movie; this can take several minutes...')
        result=render_movie(config,root,preview=False,approved=True)
    _archive_role(root,final_path.with_suffix('.validation.json'),'scientific_analysis',
        'Validated final movie stream metadata and decode checks')
    print('Full-resolution movie:',result['path'])
    return result


def validate_outputs(root):
    root=Path(root);summary=root/'analysis/summary.json'
    if not summary.is_file():raise FileNotFoundError('Analysis summary missing; run section 3.')
    config=load_configuration(root/'config.json')
    figures=[root/p for p in config.get('final_figures',[])]
    movies=[root/p for p in config.get('approved_movies',[])]
    missing=[str(p) for p in figures+movies if not p.is_file()]
    if missing:raise FileNotFoundError('Registered output missing: '+', '.join(missing))
    from PIL import Image
    for figure in figures:
        with Image.open(figure) as image:image.verify()
    from src.animation import validate_movie
    movie_checks=[]
    for movie in movies:
        movie_checks.append(validate_movie(movie,tuple(config['animation']['resolution']),
            config['animation']['fps'],sum(config['animation']['simplified_phases']
                if config['animation']['movie_type']=='simplified' else config['animation']['detailed_phases'])))
    state=readiness(root)
    report=dict(run_directory=str(root),summary=str(summary),figures=[str(p) for p in figures],
        final_movies=[str(p) for p in movies],movie_checks=movie_checks,archive_readiness=state)
    print('Output validation complete. Archive only after final visual approval.')
    print('Open archive_manager.ipynb to review and create a checksum-verified archive.')
    return report
