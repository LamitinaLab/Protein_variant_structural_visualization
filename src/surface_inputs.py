"""Verified canonical AlphaFold inputs for the standalone surface workflow."""

from datetime import datetime, timezone
from hashlib import file_digest
import json
from pathlib import Path
import re
import shutil
from urllib.parse import urlsplit
from urllib.request import urlopen

from Bio.PDB.DSSP import residue_max_acc
import numpy as np

from src.structure_utils import load_protein, write_json


UNIPROT_ACCESSION = re.compile(r'(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})')
AFDB_HOSTS = {'alphafold.ebi.ac.uk', 'www.alphafold.ebi.ac.uk', 'alphafold.com', 'www.alphafold.com'}
INPUT_PROVENANCE = 'input_provenance.json'


def canonical_accession(value: str) -> str:
    if not isinstance(value, str) or not UNIPROT_ACCESSION.fullmatch(value.strip().upper()):
        raise ValueError('Enter a canonical UniProt accession, such as O43791, without an isoform suffix.')
    return value.strip().upper()


def input_names(accession: str) -> tuple[str, str, str]:
    return f'{accession}_uniprot.json', f'{accession}_alphafold.json', f'{accession}.pdb'


def _json(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path: Path) -> str:
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def _afdb_url(url: str) -> bool:
    parsed = urlsplit(url)
    return parsed.scheme == 'https' and parsed.netloc in AFDB_HOSTS


def _model_record(directory: Path, accession: str) -> tuple[dict, dict]:
    uni_name, af_name, _ = input_names(accession)
    metadata = _json(directory / uni_name)
    if not isinstance(metadata, dict) or metadata.get('primaryAccession') != accession:
        raise ValueError(f'{accession}: UniProt primary accession does not match the request.')
    sequence_record = metadata.get('sequence')
    sequence = sequence_record.get('value') if isinstance(sequence_record, dict) else None
    if not isinstance(sequence, str) or not sequence or not re.fullmatch(r'[ACDEFGHIKLMNPQRSTVWY]+', sequence):
        raise ValueError(f'{accession}: expected a nonempty canonical sequence of standard amino acids.')
    if sequence_record.get('length') != len(sequence):
        raise ValueError(f'{accession}: UniProt sequence length is inconsistent.')
    records = _json(directory / af_name)
    if not isinstance(records, list):
        raise ValueError(f'{accession}: expected a list of AlphaFold DB prediction records.')
    candidates = []
    for record in records:
        if (not isinstance(record, dict) or record.get('uniprotAccession') != accession
                or record.get('isComplex') is True or record.get('uniprotStart') != 1
                or record.get('uniprotEnd') != len(sequence)
                or record.get('sequenceStart', 1) != 1
                or record.get('sequenceEnd', len(sequence)) != len(sequence)
                or record.get('sequence') != sequence or record.get('uniprotSequence', sequence) != sequence):
            continue
        version = record.get('latestVersion')
        entry = record.get('entryId')
        url = record.get('pdbUrl', '')
        if (type(version) is int and version > 0 and isinstance(entry, str)
                and re.fullmatch(rf'AF-{accession}-F[1-9][0-9]*', entry)
                and isinstance(url, str) and _afdb_url(url)
                and urlsplit(url).path.endswith(f'/{entry}-model_v{version}.pdb')
                and version in (record.get('allVersions') or [version])):
            candidates.append(record)
    if not candidates:
        raise ValueError(f'{accession}: no versioned full-length canonical AlphaFold monomer matches UniProt.')
    latest = max(record['latestVersion'] for record in candidates)
    chosen = [record for record in candidates if record['latestVersion'] == latest]
    if len(chosen) != 1:
        raise ValueError(f'{accession}: multiple matching latest AlphaFold entries; model selection is ambiguous.')
    return metadata, chosen[0]


def validate_model(directory: Path, accession: str) -> tuple[dict, dict]:
    """Check exact canonical numbering and distinguish PDB model dates from DB versions."""
    metadata, record = _model_record(directory, accession)
    path = directory / input_names(accession)[2]
    records = path.read_text(encoding='ascii').splitlines()
    atom_count = sum(line.startswith(('ATOM  ', 'HETATM')) for line in records)
    headers = [line for line in records if line.startswith(('HEADER', 'TITLE ', 'DBREF '))]
    title = ' '.join(line[10:].strip() for line in headers if line.startswith('TITLE '))
    if not title.startswith('ALPHAFOLD MONOMER ') or f'({accession})' not in title:
        raise ValueError(f'{accession}: missing matching AlphaFold monomer PDB title.')
    try:
        header = next(line for line in headers if line.startswith('HEADER'))
        pdb_date = datetime.strptime(header[50:59].strip(), '%d-%b-%y').date()
        model_date = datetime.fromisoformat(record['modelCreatedDate']).date()
    except (StopIteration, KeyError, TypeError, ValueError) as error:
        raise ValueError(f'{accession}: cannot verify the PDB creation date against AlphaFold metadata.') from error
    if pdb_date != model_date:
        raise ValueError(f'{accession}: PDB creation date differs from the selected AlphaFold record.')

    protein = load_protein(accession, cache_dir=directory)
    residues = protein['residues']
    chain = residues[0].parent
    if len(protein['structure']) != 1 or len(chain) != len(residues):
        raise ValueError(f'{accession}: expected one monomer model with only canonical polymer residues.')
    if atom_count != sum(len(residue) for residue in residues):
        raise ValueError(f'{accession}: duplicate or unparsed PDB atom records.')
    if record.get('chainId') and record['chainId'] != chain.id:
        raise ValueError(f'{accession}: PDB chain differs from the selected AlphaFold record.')
    dbref = [line.split() for line in headers if line.startswith('DBREF ')]
    if dbref and not (len(dbref) == 1 and dbref[0][2:7] == [chain.id, '1', str(len(residues)), 'UNP', accession]
                      and dbref[0][-2:] == ['1', str(len(residues))]):
        raise ValueError(f'{accession}: PDB DBREF does not match canonical UniProt numbering.')
    for residue in residues:
        if residue.resname not in residue_max_acc['Wilke'] or not all(atom in residue for atom in ('N', 'CA', 'C', 'O')):
            raise ValueError(f'{accession}: missing standard backbone or RSA scale at residue {residue.id[1]}.')
        if any(atom.is_disordered() or not np.isfinite(atom.coord).all() or not 0 <= atom.bfactor <= 100
               or abs(atom.bfactor - residue['CA'].bfactor) > 0.011 for atom in residue):
            raise ValueError(f'{accession}: invalid atoms or AlphaFold pLDDT at residue {residue.id[1]}.')

    genes = metadata.get('genes') or []
    gene = next((item['geneName']['value'] for item in genes if item.get('geneName')), record.get('gene'))
    model = dict(accession=accession, entry_id=record['entryId'], version=record['latestVersion'],
                 pdb_url=record['pdbUrl'], model_date=str(model_date), chain=chain.id, length=len(residues),
                 gene=gene, organism=(metadata.get('organism') or {}).get('scientificName'))
    return protein, model


def _source_files(source: Path, accession: str) -> tuple[Path, dict, dict, dict]:
    """Use an existing surface provenance, correspondence methodology or archive checksum record."""
    if (source / 'inputs' / INPUT_PROVENANCE).is_file():
        source = source / 'inputs'
    if (source / INPUT_PROVENANCE).is_file():
        proof = source / INPUT_PROVENANCE
        saved = _json(proof)
        if saved.get('schema_version') != 1:
            raise ValueError('Unsupported surface input provenance schema.')
        expected = saved['sha256']
        directory = source
        provenance = dict(kind='verified_surface_input', proof_sha256=digest(proof))
        model = saved['model']
    else:
        directory = source / 'structures'
        manifest = source / 'manifest.json'
        methodology = source / 'analysis' / 'methodology.json'
        if manifest.is_file():
            expected = {item['path']: item['sha256'] for item in _json(manifest)['files']}
            provenance = dict(kind='correspondence_archive', proof_sha256=digest(manifest))
        elif methodology.is_file():
            expected = _json(methodology)['input_sha256']
            provenance = dict(kind='correspondence_run', proof_sha256=digest(methodology))
        else:
            raise ValueError('Offline input source requires surface input provenance, an archive manifest, '
                             'or a correspondence methodology input checksums record.')
        expected = {name: expected.get(f'structures/{name}') for name in input_names(accession)}
        model = {}
    for name in input_names(accession):
        path = directory / name
        if path.is_symlink() or not path.is_file() or not expected.get(name) or digest(path) != expected[name]:
            raise ValueError(f'{accession}: missing or checksum-mismatched input {name}.')
    return directory, provenance, model, expected


def verify_replay_source(source: Path, accession: str, frozen_checksums: dict) -> None:
    """Reject an explicit source change when the run already owns validated inputs."""
    _, _, _, expected = _source_files(source, accession)
    if any(expected[name] != frozen_checksums[name] for name in input_names(accession)):
        raise ValueError('The requested source differs from the frozen inputs. Choose a new surface run directory.')


def _download(url: str, target: Path, allowed_hosts: set[str]) -> None:
    with urlopen(url, timeout=90) as response:
        final = urlsplit(response.geturl())
        if final.scheme != 'https' or final.netloc not in allowed_hosts:
            raise ValueError(f'Unexpected source for {target.name}: {response.geturl()}')
        with target.open('wb') as stream:
            shutil.copyfileobj(response, stream)


def acquire_model(directory: Path, accession: str, *, source: Path | None, offline: bool) -> None:
    """Acquire and seal the exact validated bytes in a new staging directory."""
    names = input_names(accession)
    expected_model = {}
    if source is None:
        if offline:
            raise FileNotFoundError('Offline mode requires a populated run or a verified input source.')
        uni_url = f'https://rest.uniprot.org/uniprotkb/{accession}.json'
        af_url = f'https://alphafold.ebi.ac.uk/api/prediction/{accession}'
        _download(uni_url, directory / names[0], {'rest.uniprot.org'})
        _download(af_url, directory / names[1], AFDB_HOSTS)
        _, record = _model_record(directory, accession)
        _download(record['pdbUrl'], directory / names[2], AFDB_HOSTS)
        provenance = dict(kind='versioned_database_download', uniprot_url=uni_url, alphafold_api_url=af_url)
    else:
        source_dir, provenance, expected_model, expected = _source_files(source, accession)
        for name in names:
            shutil.copyfile(source_dir / name, directory / name)
            if expected[name] != digest(directory / name):
                raise ValueError(f'Input changed during copy: {name}')

    _, model = validate_model(directory, accession)
    if expected_model and any(expected_model.get(key) != model[key]
                              for key in ('accession', 'entry_id', 'version', 'pdb_url')):
        raise ValueError(f'{accession}: validated model identity differs from the source provenance.')
    write_json(directory / INPUT_PROVENANCE,
               dict(schema_version=1, model=model, source=provenance, recorded_utc=datetime.now(timezone.utc).isoformat(),
                    sha256={name: digest(directory / name) for name in names}))
