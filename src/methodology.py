"""Scientific method identity, provenance and explicit resume compatibility."""
import hashlib
import subprocess
from pathlib import Path

VERSION='3.0.0'
ENGINE='shared_protein_pair_site_analysis'
SOURCES=('sequence','tm_align','consensus')

def provenance(root,structural):
    source=Path(__file__).resolve().parent
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(source.glob('*.py'))}
    def git(*args):
        result=subprocess.run(['git',*args],cwd=source.parent,capture_output=True,text=True)
        return result.stdout.strip() if result.returncode==0 else None
    return dict(version=VERSION,engine=ENGINE,
        components=dict(sequence='unchanged_pairwise_global_v1',independent_structure='unchanged_tm_align_v1',
                        local_fit='independent_kabsch_local_rejection_bilateral_v3'),
        correspondence_sources=list(SOURCES),thresholds=structural,
        source_revision=git('rev-parse','HEAD'),source_dirty=bool(git('status','--porcelain')),
        source_sha256=hashes,input_sha256={p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((Path(root)/'structures').glob('*')) if p.is_file()})

def check_resume(summary):
    saved=summary.get('methodology',{}).get('version')
    if saved!=VERSION:
        raise ValueError(f'Results use methodology {saved or "legacy/unversioned"}; current methodology is {VERSION}. '
                         'Review historical results read-only or initialize a new run with cached inputs.')
