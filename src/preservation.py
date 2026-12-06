"""Historical asset checks plus audited, backup-backed notebook/doc refactors."""
from pathlib import Path
import hashlib,json,zipfile


def recorded_relative_path(value):
    """Read relative paths recorded on either Windows or POSIX."""
    return Path(str(value).replace('\\', '/'))


def verify_manifest(original):
    ledger_path=Path('maintenance/refactor_changes.json')
    ledger=json.loads(ledger_path.read_text()) if ledger_path.exists() else {}
    failures=[]
    for name,expected in original.items():
        p=recorded_relative_path(name)
        if p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==expected:continue
        entry=ledger.get(name)
        if entry and p.is_file() and p.parent==Path('.') and (p.suffix=='.ipynb' or p.name in ('README.md','.gitignore','requirements.txt','pytest.ini')):
            with zipfile.ZipFile(entry['verified_backup']) as z:
                backed=hashlib.sha256(z.read(name)).hexdigest()
            if backed==expected==entry['before_sha256'] and hashlib.sha256(p.read_bytes()).hexdigest()==entry['after_sha256']:
                continue
        failures.append(name)
    if failures:raise AssertionError(f'Unapproved or unbacked changes to preserved files: {failures}')
    return len(original)
