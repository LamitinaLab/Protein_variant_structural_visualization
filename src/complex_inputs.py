"""Discover and inventory AlphaFold Server v3 results without extracting archives."""

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
from stat import S_IFDIR, S_IFREG, S_IFMT
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile


_FILE = re.compile(r'(fold_.+)_(model|summary_confidences|full_data)_(\d+)\.(cif|json)')
_REQUEST = re.compile(r'(fold_.+)_job_request\.json')
_SUFFIX = {'model': 'cif', 'summary_confidences': 'json', 'full_data': 'json'}
STANDARD = frozenset('ACDEFGHIKLMNPQRSTVWY')


def digest(path: Path) -> str:
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def json_data(data: bytes, name: str):
    def collect(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError('duplicate JSON keys')
        return result

    def reject_constant(value):
        raise ValueError(f'nonfinite JSON constant {value}')

    try:
        return json.loads(data, object_pairs_hook=collect, parse_constant=reject_constant)
    except (ValueError, UnicodeError) as exc:
        raise ValueError(f'{name}: invalid JSON ({exc}).') from exc


def _safe_name(name: str) -> str:
    parts = name.rstrip('/').split('/')
    if any(not p or p in ('.', '..') or p.rstrip(' .') != p
           or re.search(r'[\\:<>"|?*\x00-\x1f]', p) or PureWindowsPath(p).is_reserved() for p in parts):
        raise ValueError(f'Unsafe result path: {name!r}.')
    return '/'.join(parts)


@dataclass(frozen=True)
class ModelFiles:
    rank: int
    model: str
    summary_confidences: str
    full_data: str


@dataclass(frozen=True)
class Job:
    request_name: str
    request: dict
    submitted: tuple[str, ...]
    models: tuple[ModelFiles, ...]
    terms: str | None


def _discover(names: list[str], read) -> Job:
    requests = [(name, match[1]) for name in names if (match := _REQUEST.fullmatch(PurePosixPath(name).name))]
    if len(requests) != 1:
        raise ValueError('Expected one AlphaFold Server fold_*_job_request.json and its matching model triplets.')
    request_name, prefix = requests[0]
    request = json_data(read(request_name), request_name)
    if (not isinstance(request, list) or len(request) != 1 or not isinstance(request[0], dict)
            or request[0].get('dialect') != 'alphafoldserver' or request[0].get('version') != 3):
        raise ValueError('Expected one AlphaFold Server dialect v3 job. Local AlphaFold 3 output is unsupported.')
    request = request[0]
    sequences = request.get('sequences')
    if not isinstance(sequences, list) or not sequences:
        raise ValueError('Server request lacks submitted sequences.')
    submitted = []
    for entry in sequences:
        if not isinstance(entry, dict) or set(entry) != {'proteinChain'} or not isinstance(entry['proteinChain'], dict):
            raise ValueError('Only standard protein chains are supported. Found an unsupported submitted entity.')
        chain = entry['proteinChain']
        sequence, count = chain.get('sequence'), chain.get('count')
        if (not isinstance(sequence, str) or not sequence or set(sequence) - STANDARD or chain.get('modifications')
                or type(count) is not int or count < 1):
            raise ValueError('Invalid protein sequence or copy count, or unsupported residue modifications.')
        submitted.extend([sequence] * count)

    by_rank = {}
    for name in names:
        match = _FILE.fullmatch(PurePosixPath(name).name)
        if not match:
            continue
        stem, role, rank, suffix = match.groups()
        if stem != prefix or suffix != _SUFFIX[role]:
            raise ValueError(f'Mismatched model association for {name} and {request_name}.')
        entries = by_rank.setdefault(int(rank), {})
        if role in entries:
            raise ValueError(f'Duplicate {role} association for model rank {rank}.')
        entries[role] = name
    if not by_rank or sorted(by_rank) != list(range(len(by_rank))):
        raise ValueError('Missing model ranks. Expected a consecutive series starting at rank 0.')
    for rank, entries in sorted(by_rank.items()):
        if missing := _SUFFIX.keys() - entries.keys():
            raise ValueError(f'Missing files for model rank {rank}: {", ".join(sorted(missing))}.')
    terms = [name for name in names if PurePosixPath(name).name.casefold() == 'terms_of_use.md']
    if len(terms) > 1:
        raise ValueError('Ambiguous bundled terms_of_use.md files.')
    return Job(request_name, request, tuple(submitted),
               tuple(ModelFiles(rank, **entries) for rank, entries in sorted(by_rank.items())),
               terms[0] if terms else None)


@contextmanager
def open_bundle(path: Path):
    """Yield archive or directory member streams with identical POSIX member names."""
    seen, names, spellings = {}, [], {}

    def add(name, directory=False):
        name = _safe_name(name)
        relative = PurePosixPath(name)
        for prefix in (relative, *relative.parents):
            spelling = prefix.as_posix()
            previous = spellings.setdefault(spelling.casefold(), spelling)
            if previous != spelling:
                raise ValueError(f'Case-ambiguous result path: {name!r}.')
        key = name.casefold()
        if key in seen:
            raise ValueError(f'Duplicate or case-ambiguous result path: {name!r}.')
        seen[key] = directory
        if not directory:
            names.append(name)

    def checked():
        for key in seen:
            if any(seen.get(str(parent)) is False for parent in PurePosixPath(key).parents):
                raise ValueError(f'Result file also used as a directory: {key!r}.')
        return sorted(names)

    if path.is_dir():
        def fail(error):
            raise error

        for root, dirs, files in os.walk(path, onerror=fail):
            for leaf in (*dirs, *files):
                member = Path(root) / leaf
                if member.is_symlink() or member.is_junction() or (leaf in files and not member.is_file()):
                    raise ValueError(f'Unsupported result entry: {member.relative_to(path).as_posix()}.')
                add(member.relative_to(path).as_posix(), leaf in dirs)
        yield checked(), lambda name: (path / name).open('rb')
    elif path.is_file() and path.suffix.lower() == '.zip':
        with ZipFile(path) as bundle:
            for member in bundle.infolist():
                mode = S_IFMT(member.external_attr >> 16)
                if (mode not in (0, S_IFDIR if member.is_dir() else S_IFREG) or member.flag_bits & 1
                        or member.compress_type not in (ZIP_STORED, ZIP_DEFLATED)):
                    raise ValueError(f'Unsupported ZIP entry: {member.orig_filename!r}.')
                add(member.orig_filename, member.is_dir())
            yield checked(), bundle.open
    else:
        raise FileNotFoundError(f'Expected an AlphaFold Server ZIP or extracted directory: {path}')


def bundle_fingerprint(inventory: list[dict]) -> str:
    """Hash member paths and contents independent of ZIP compression and timestamps."""
    return sha256(json.dumps(inventory, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
