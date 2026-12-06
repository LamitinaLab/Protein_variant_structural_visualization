"""One-time migration of minimum cached inputs used by regression tests."""
from pathlib import Path, PureWindowsPath
import json,shutil,hashlib

root=Path(__file__).resolve().parents[1];target=root/'tests/fixtures'
paths=[]
paths += ['requirements.txt']
paths += [p.relative_to(root).as_posix() for p in (root/'structures').glob('*') if p.is_file()]
e=root/'output/analysis/equivalence_v2'
names=['alternative_candidate_ranking.csv','sequence_alignment_sensitivity.csv','alignment_method_comparison.csv',
       'domain_annotations.json','independent_domain_TM_summary.json','independent_structural_summary.json']
paths += [f'output/analysis/equivalence_v2/{name}' for name in names]
paths += [f'output/analysis/equivalence_v2/transforms/{name}.json' for name in
          ('global_sequence_refined','local_10_guard2_N_CA_C_sequence','domain_sequence')]
paths += ['output/analysis/presentation_v2/preview_frame_measurements.csv',
          'output/analysis/simplified_presentation/configuration.json',
          'output/analysis/final_view_options/camera_views.json',
          'output/analysis/final_view_options/candidate_views.json',
          'output/analysis/final_view_options/selected_camera.json',
          'pnpt1/config.json','pnpt1/analysis/summary.json']
paths += [p.relative_to(root).as_posix() for p in (root/'pnpt1/structures').glob('*') if p.is_file()]
paths += [p.relative_to(root).as_posix() for p in (root/'pnpt1/analysis/transforms').glob('*.json')]
views=json.loads((root/'output/analysis/final_view_options/candidate_views.json').read_text())
paths += [PureWindowsPath(r['path']).as_posix() for r in views]
for name in sorted(set(paths)):
    source=root/name;dest=target/name;dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(source,dest)
    assert hashlib.sha256(source.read_bytes()).digest()==hashlib.sha256(dest.read_bytes()).digest()
protected=[name for name in paths if name.startswith('structures/') or '/transforms/' in name]
manifest={name:hashlib.sha256((target/name).read_bytes()).hexdigest() for name in sorted(set(protected))}
for name in ('output/analysis/presentation_v2/preserved_results.json',
             'output/analysis/final_view_options/preserved_files.json'):
    dest=target/name;dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(manifest,indent=2))
print(f'Migrated {len(set(paths))} read-only test inputs and two preservation manifests.')
