"""Explicit transform selection independent of positional correspondence approval."""
import json
from pathlib import Path

def transform_path(root,report,alignment):
    root=Path(root)
    if alignment=='global':return root/'analysis/global_transform.json'
    base=root/'analysis/sites'/f'{report["human_aa"]}{report["human_site"]}'
    if alignment=='domain':return base/'domain_alignment.json'
    if alignment=='local':return base/'transforms/local.json'
    parts=alignment.split(':')
    if len(parts)!=3 or parts[0]!='local' or parts[1] not in ('sequence','tm_align','consensus'):
        raise ValueError('Use global, domain, local, or local:SOURCE:WINDOW.')
    window=int(parts[2])
    rows=report.get('local_methods',{}).get(parts[1],[])
    if not any(r['window']==window and r.get('valid') for r in rows):
        raise ValueError(f'No valid {alignment} fit for {report["human_site"]}.')
    return base/'transforms'/f'local_{parts[1]}_{window}.json'

def load_transform(root,report,alignment):
    path=transform_path(root,report,alignment)
    if not path.is_file():raise ValueError(f'Required valid transformation missing: {path}')
    result=json.loads(path.read_text())
    if alignment=='domain':result=result.get('sequence_constrained')
    if not result or 'matrix' not in result:raise ValueError(f'Invalid transformation: {path}')
    return result
