"""Copy-only, checksum-verified archives and read-only review helpers.

No cleanup or deletion API is exposed. Existing run and archive directories are
never overwritten. Unknown active-run files require explicit disposition.
"""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import csv,hashlib,importlib.metadata,json,os,platform,re,shutil,subprocess,sys,uuid
import pandas as pd
from src.pipeline import safe_file,load_summary
from src.run_config import load_configuration,save_configuration,configuration_template


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def identifier(value):
    if not value or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',str(value)) or '..' in str(value):
        raise ValueError('Use a nonempty identifier containing letters, numbers, underscore, dot or hyphen.')
    return str(value)


def readiness(root,archive_mode=False):
    root=Path(root);config=load_configuration(root/'config.json')
    required=config.get('required_files',[])
    summary_path=root/'analysis/summary.json'
    summary=json.loads(summary_path.read_text(encoding='utf-8')) if summary_path.is_file() else {}
    multisite=isinstance(summary,dict) and isinstance(summary.get('sites'),list) and 'shared' in summary
    minimum=['analysis/summary.json','analysis/summary.md','analysis/sequence_alignment.txt',
        'analysis/global_transform.json' if multisite else 'analysis/transforms/global.json']
    required=list(dict.fromkeys(minimum+required+config.get('final_figures',[])+config.get('approved_movies',[])))
    missing=[p for p in required if not safe_file(root,p).is_file()]
    from src.visualization_outputs import validate_current
    missing.extend(validate_current(root,include_preview=not (archive_mode or (root/'manifest.json').is_file()),require_final=True))
    files=[p for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    return dict(ready=not missing,missing=missing,required=required,files=len(files),bytes=sum(p.stat().st_size for p in files),
                run_id=config['run_id'],human=config['human'],model=config['model'],variant=config['variant'],analysis_date=config.get('analysis_date'))


def plan_archive(active_run,archive_root,archive_name,include_movies=True,include_structures=True,
                 include_source=True,include_notebook=True,notebook_name='PNPT1_analysis.ipynb',
                 source_root='src',production_source=None,exclude_files=None,additional_source_files=None):
    root=Path(active_run);target=Path(archive_root)/identifier(archive_name)
    cfg=load_configuration(root/'config.json');rows=[];exclude_files=exclude_files or {}
    registry_path=root/'archive_payload.json'
    registry={r['path']:r for r in json.loads(registry_path.read_text())} if registry_path.exists() else {}
    for path in sorted(root.rglob('*')):
        if not path.is_file():continue
        if path.is_symlink():raise ValueError('Archive inputs must not be symlinks.')
        rel=path.relative_to(root).as_posix();safe_file(root,rel)
        role=registry.get(rel,{}).get('role');decision='copy';reason=registry.get(rel,{}).get('reason','')
        if '__pycache__' in path.parts or path.suffix=='.pyc':decision='exclude';reason='Regenerable bytecode'
        elif rel in exclude_files:decision='exclude';reason=exclude_files[rel]
        elif role in ('preview_movie','debug','temporary','prototype'):decision='exclude';reason='Explicit output role excluded from permanent archive'
        elif rel.startswith('movies/') and not include_movies:decision='exclude';reason='Final movies disabled by archive configuration'
        elif rel.startswith('structures/') and not include_structures:decision='exclude';reason='Original structures disabled by archive configuration'
        elif path.suffix=='.ipynb' and not include_notebook:decision='exclude';reason='Notebook disabled by archive configuration'
        elif rel in registry or rel in ('config.json','archive_payload.json') or rel.startswith('analysis/'):
            role=role or 'scientific_analysis'
        elif rel.startswith('structures/'):role='original_structure'
        elif rel in cfg.get('approved_movies',[]):role='approved_movie'
        elif rel in cfg.get('final_figures',[]):role='final_figure'
        elif rel==notebook_name:role='executed_notebook'
        else:decision='ambiguous';reason='Unregistered active-run file; choose an explicit role or exclusion reason'
        rows.append(dict(source=str(path),destination=rel,bytes=path.stat().st_size,decision=decision,role=role,reason=reason))
    if include_source:
        for p in sorted(Path(source_root).glob('*.py')):
            rows.append(dict(source=str(p),destination='source_snapshot/src/'+p.name,bytes=p.stat().st_size,
                             decision='copy',role='frozen_source',reason='Archive-owned implementation independent of shared future code'))
        for p in [Path('scripts/download.py')]:
            rows.append(dict(source=str(p),destination='source_snapshot/scripts/'+p.name,bytes=p.stat().st_size,decision='copy',role='frozen_source_dependency',reason='Legacy module import dependency'))
        for p in [Path(name) for name in (additional_source_files or [])]:
            if not p.is_file() or p.suffix!='.py':raise ValueError(f'Additional source file missing or not Python: {p}')
            rows.append(dict(source=str(p),destination='source_snapshot/scripts/'+p.name,bytes=p.stat().st_size,
                             decision='copy',role='frozen_run_source',reason='Exact run-specific orchestration used for the completed analysis or film'))
    for p in [Path('requirements.txt')]:
        rows.append(dict(source=str(p),destination=p.name,bytes=p.stat().st_size,decision='copy',role='environment_specification',reason='Pinned installed environment'))
    if production_source:
        for p in sorted(Path(production_source).rglob('*.py')):
            rows.append(dict(source=str(p),destination='production_source/'+p.relative_to(production_source).as_posix(),bytes=p.stat().st_size,
                decision='copy',role='original_production_source',reason='Exact source used for completed PNPT1 analysis and approved films, captured before refactoring'))
    duplicates=[r['destination'] for r in rows if sum(x['destination']==r['destination'] for x in rows)>1]
    if duplicates:raise ValueError(f'Duplicate archive destinations: {duplicates}')
    return dict(active_run=str(root),destination=str(target),files=rows,estimated_bytes=sum(r['bytes'] for r in rows if r['decision']=='copy'),
        ambiguous=[r for r in rows if r['decision']=='ambiguous'],readiness=readiness(root),
        generated_files=['README.md','manifest.json','archive_validation.json'],notebook_name=notebook_name,
        options=dict(include_movies=include_movies,include_structures=include_structures,
                     include_source=include_source,include_notebook=include_notebook))


def check_movie(path):
    import imageio_ffmpeg
    exe=imageio_ffmpeg.get_ffmpeg_exe()
    process=subprocess.run([exe,'-hide_banner','-i',str(path)],capture_output=True,text=True)
    info=process.stderr
    if 'Video: h264' not in info or 'yuv420p' not in info:raise ValueError(f'Unsupported archived movie: {path}')
    wh=re.search(r'\b(\d{3,5})x(\d{3,5})\b',info);fps=re.search(r'(\d+(?:\.\d+)?) fps',info)
    duration=re.search(r'Duration: (\d+):(\d+):(\d+(?:\.\d+)?)',info)
    if not wh or not fps or not duration:raise ValueError('Cannot read movie stream metadata.')
    width,height=map(int,wh.groups());rate=float(fps[1]);seconds=int(duration[1])*3600+int(duration[2])*60+float(duration[3])
    for t in (0,seconds/2,max(0,seconds-1/rate)):
        decoded=subprocess.run([exe,'-v','error','-ss',str(t),'-i',str(path),'-frames:v','1','-f','rawvideo','-pix_fmt','rgb24','pipe:1'],capture_output=True)
        if decoded.returncode or len(decoded.stdout)!=width*height*3:raise ValueError(f'Cannot decode {path} at {t}.')
    return dict(resolution=[width,height],fps=rate,duration=seconds,codec='h264',pixel_format='yuv420p',decoded_samples=3)


def validate_archive(directory,verify_imports=True,decode_movies=True):
    root=Path(directory);cfg=load_configuration(root/'config.json');ready=readiness(root,archive_mode=True)
    if not ready['ready']:raise ValueError(f'Archive missing required files: {ready["missing"]}')
    for p in root.rglob('*.ipynb'):
        import nbformat
        n=nbformat.read(p,as_version=4);nbformat.validate(n)
        if any(o.output_type=='error' for c in n.cells if c.cell_type=='code' for o in c.get('outputs',[])):
            raise ValueError(f'Archived notebook has error output: {p}')
    manifest_path=root/'manifest.json'
    if manifest_path.exists():
        manifest=json.loads(manifest_path.read_text())
        for entry in manifest['files']:
            p=safe_file(root,entry['path'])
            if not p.is_file() or p.stat().st_size!=entry['bytes'] or digest(p)!=entry['sha256']:
                raise ValueError(f'Checksum mismatch: {entry["path"]}')
        actual={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and p.name!='manifest.json'}
        if actual!={e['path'] for e in manifest['files']}:raise ValueError('Archive contains missing or unexpected files.')
    hardcoded=[]
    for p in list((root/'source_snapshot').rglob('*.py'))+list(root.glob('*.ipynb')):
        text=p.read_text(encoding='utf-8')
        if re.search(r'C:[/\\]+Users[/\\]',text) or re.search(r'[/]home/[^/]+/',text):hardcoded.append(str(p.relative_to(root)))
    if hardcoded:raise ValueError(f'Active-machine paths in archive code/notebook: {hardcoded}')
    imports=[]
    if verify_imports and (root/'source_snapshot/src').exists():
        modules=[p.stem for p in (root/'source_snapshot/src').glob('*.py') if p.stem!='__init__']
        code="import sys,importlib;sys.dont_write_bytecode=True;sys.path.insert(0,'source_snapshot');"+\
             ';'.join('importlib.import_module('+repr('src.'+name)+')' for name in modules)
        env=os.environ.copy();env['PYTHONDONTWRITEBYTECODE']='1'
        result=subprocess.run([sys.executable,'-B','-c',code],cwd=root.resolve(),capture_output=True,text=True,env=env)
        if result.returncode:raise ValueError('Archive snapshot import failed: '+result.stderr[-3000:])
        imports=modules
    movies={name:check_movie(safe_file(root,name)) for name in cfg.get('approved_movies',[])} if decode_movies else {}
    return dict(valid=True,required_files_present=True,notebooks_readable=True,configuration_valid=True,
        checksum_files_verified=len(json.loads(manifest_path.read_text())['files']) if manifest_path.exists() else 0,
        snapshot_modules_imported=imports,mutable_workspace_paths=[],movies=movies)


def create_archive(plan,archive_id=None,index_root=None):
    if plan['ambiguous']:raise ValueError('Resolve ambiguous files before archiving.')
    if not plan['readiness']['ready']:raise ValueError('Run is not archive-ready.')
    target=Path(plan['destination']);identifier(target.name)
    if target.exists():raise FileExistsError('Archive already exists; choose a new run identifier.')
    index=Path(index_root or target.parent)/'archive_index.csv'
    cfg=load_configuration(Path(plan['active_run'])/'config.json')
    if index.exists() and (archive_id or cfg['run_id']) in set(pd.read_csv(index).archive_id):
        raise ValueError('Duplicate archive identifier in index; choose a new run identifier.')
    target.parent.mkdir(parents=True,exist_ok=True)
    staging=target.parent/('.creating_'+uuid.uuid4().hex);staging.mkdir()
    for entry in plan['files']:
        if entry['decision']!='copy':continue
        dest=safe_file(staging,entry['destination']);dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(entry['source'],dest)
        if digest(entry['source'])!=digest(dest):raise IOError('Archive copy checksum mismatch.')
    cfg=load_configuration(staging/'config.json');summary=load_summary(staging)
    options=plan.get('options',{})
    omitted=[r['destination'] for r in plan['files'] if r['decision']=='exclude']
    if omitted:
        # Optional exclusions are visible in the archived configuration and manifest.
        # Original active configuration remains unchanged.
        cfg['archive_options']=options
        cfg['archive_omitted_files']=omitted
        for key in ('required_files','approved_movies','final_figures'):
            cfg[key]=[p for p in cfg.get(key,[]) if p not in omitted]
        if cfg.get('animation',{}).get('preview_artifact') in omitted:
            cfg['animation']['preview_artifact']=None
        save_configuration(staging/'config.json',cfg)
    readme=f'''# {cfg['run_name']}

This is an immutable, self-contained scientific record. Open `{plan.get('notebook_name','PNPT1_analysis.ipynb')}`
from this directory using a Python environment matching requirements.txt. The notebook reads cached evidence;
expensive analysis/rendering cells are disabled by default. Source imports prefer source_snapshot/.

`structures/` retains original models and metadata; `analysis/` contains all supporting evidence and transforms;
`figures/` and `movies/` contain approved assets and explicitly preserved historical visualizations. Scientific interpretation is in
`analysis/summary.md` and `analysis/summary.json`. No variant-effect or functional-equivalence prediction is implied.

`source_snapshot/` freezes the reader/pipeline and included run orchestration. `production_source/`,
when present, preserves the original production implementation. `provenance.json`, when present, maps
archived evidence to historical filenames for replay in a NEW working copy. Do not run write-producing
scripts inside this archive. Use restore_archive() first.

No virtual environment, preview movies, camera scans, temporary frames, package caches or safety backups
are included. System font discovery may use a conditional Windows font path with a Pillow fallback on macOS.
All scientific inputs, cached notebook files and runtime source imports resolve within this archive.
Manifest checksums exclude only manifest.json itself to avoid a self-referential hash.
Archive inclusion options: {json.dumps(options)}.
Explicitly omitted inputs/assets: {json.dumps(omitted)}.
Disabling original structures or source reduces offline reproducibility; restore those inputs before recomputation.
'''
    (staging/'README.md').write_text(readme,encoding='utf-8')
    checked=validate_archive(staging)
    (staging/'archive_validation.json').write_text(json.dumps(checked,indent=2),encoding='utf-8')
    files=[dict(path=p.relative_to(staging).as_posix(),bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(staging.rglob('*')) if p.is_file()]
    packages={d.metadata['Name']:d.version for d in importlib.metadata.distributions()}
    try:commit=subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True).stdout.strip() or None
    except OSError:commit=None
    manifest=dict(schema_version=1,archive_id=archive_id or cfg['run_id'],created_at=datetime.now(ZoneInfo('America/New_York')).isoformat(),
        protein_identifiers=dict(human=cfg['human'],model=cfg['model']),variant=cfg['variant'],
        structure_identifiers=summary.get('model_identifiers'),python_version=platform.python_version(),package_versions=packages,
        source_git_commit=commit,methodology=summary.get('methodology'),analysis_configuration=cfg,scientific_summary=summary,validation=checked,
        archive_options=options,omitted_files=omitted,
        total_payload_bytes=sum(f['bytes'] for f in files),files=files)
    (staging/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    validate_archive(staging,verify_imports=False,decode_movies=False)
    if target.exists():raise FileExistsError('Archive destination appeared during creation.')
    staging.rename(target)
    update_index(index_root or target.parent,target)
    return target


def update_index(archive_root,archive_directory):
    root=Path(archive_root);root.mkdir(parents=True,exist_ok=True)
    p=Path(archive_directory);m=json.loads((p/'manifest.json').read_text());s=m['scientific_summary'];c=m['analysis_configuration'];st=s.get('structural',{})
    suffix='del' if c['variant']['type']=='deletion' else ' '+c['variant']['type']
    row=dict(archive_id=m['archive_id'],human_gene=c['human']['gene'],model_gene=c['model']['gene'],
        human_variant=f"{c['variant']['expected_human_aa']}{c['variant']['human_residue']}{suffix}",
        model_variant=f"{s.get('mapped_model_aa','')}{s.get('mapped_model_residue','')}{suffix}",human_accession=c['human']['accession'],
        model_accession=c['model']['accession'],model_organism=c['model']['species'],archive_date=m['created_at'],
        sequence_identity=s.get('sequence',{}).get('identity_percent'),sequence_alignment_support=s.get('sequence_support_settings'),
        global_RMSD=st.get('global',{}).get('rmsd_A'),domain_RMSD=st.get('domain',{}).get('rmsd_A'),local_RMSD=st.get('local',{}).get('rmsd_A'),
        variant_CA_separation=st.get('local',{}).get('variant_ca_distance_A'),human_plddt=s.get('plddt',{}).get('human'),
        model_plddt=s.get('plddt',{}).get('model'),final_interpretation=s.get('interpretation'),
        archive_path=os.path.relpath(p.resolve(),root.resolve()),archive_bytes=sum(f.stat().st_size for f in p.rglob('*') if f.is_file()),validation_status='validated')
    index=root/'archive_index.csv';df=pd.read_csv(index) if index.exists() else pd.DataFrame()
    if not df.empty and row['archive_id'] in set(df.archive_id):raise ValueError('Duplicate archive identifier in index.')
    df=pd.concat([df,pd.DataFrame([row])],ignore_index=True);df.to_csv(index,index=False)
    (root/'archive_index.json').write_text(df.to_json(orient='records',indent=2),encoding='utf-8')


def browse_archives(archive_root='archive',**filters):
    path=Path(archive_root)/'archive_index.csv';df=pd.read_csv(path) if path.exists() else pd.DataFrame()
    for key,value in filters.items():
        if value is not None and not df.empty:
            if key not in df:raise ValueError(f'Unknown index field: {key}')
            df=df.loc[df[key].astype(str).str.contains(str(value),case=False,regex=False)]
    return df


def review_archive(directory):
    root=Path(directory)
    return dict(summary=load_summary(root),config=load_configuration(root/'config.json'),
        sequence=(root/'analysis/sequence_alignment.txt').read_text(),notebooks=list(root.glob('*.ipynb')),
        figures=[safe_file(root,p) for p in load_configuration(root/'config.json').get('final_figures',[])],
        movies=[safe_file(root,p) for p in load_configuration(root/'config.json').get('approved_movies',[])],
        candidate_table=root/'analysis/candidate_comparison.csv',structural_summary=load_summary(root).get('structural'))


def restore_archive(directory,destination,new_run_id):
    source=Path(directory).resolve();dest=Path(destination).resolve();identifier(new_run_id)
    if dest==source or dest.is_relative_to(source):raise ValueError('Restore destination must be outside the immutable archive.')
    if dest.exists():raise FileExistsError('Restore destination already exists.')
    validate_archive(source,verify_imports=False,decode_movies=False);shutil.copytree(source,dest)
    shutil.copy2(dest/'config.json',dest/'archived_config.json')
    cfg=load_configuration(dest/'config.json');cfg['run_id']=new_run_id;cfg['run_name']=new_run_id
    save_configuration(dest/'config.json',cfg)
    # Preserve the archived configuration and add a separate working-copy identity.
    (dest/'working_copy.json').write_text(json.dumps(dict(new_run_id=new_run_id,restored_from=str(source),original_archive_unchanged=True),indent=2))
    return dest


def reconstruct_production_workspace(directory,destination):
    """Optional legacy-layout replay in a NEW directory, never inside an archive."""
    source=Path(directory).resolve();dest=Path(destination).resolve()
    if dest.exists() or dest.is_relative_to(source):raise FileExistsError('Choose a new directory outside the archive.')
    validate_archive(source,verify_imports=False,decode_movies=False);dest.mkdir(parents=True)
    provenance=json.loads((source/'provenance.json').read_text())
    for archived,original in provenance['mapping'].items():
        target=safe_file(dest,original);target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            if digest(target)!=digest(safe_file(source,archived)):raise ValueError('Conflicting legacy layout mapping.')
        else:shutil.copy2(safe_file(source,archived),target)
    for original,archived in provenance.get('legacy_aliases',{}).items():
        target=safe_file(dest,original);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(safe_file(source,archived),target)
    for p in (source/'production_source').rglob('*.py'):
        target=dest/p.relative_to(source/'production_source');target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
    shutil.copy2(source/'requirements.txt',dest/'requirements.txt')
    return dest


def initialize_run(destination,run_id,config=None):
    dest=Path(destination);identifier(run_id)
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError('Destination contains results. Archive/review it first or choose a NEW directory; no cleanup performed.')
    dest.mkdir(parents=True,exist_ok=True)
    for name in ('structures','analysis','figures','movies'):(dest/name).mkdir(exist_ok=True)
    cfg=config or configuration_template();cfg={**cfg,'run_id':run_id,'run_name':cfg.get('run_name') or run_id}
    save_configuration(dest/'config.json',cfg)
    return dest
