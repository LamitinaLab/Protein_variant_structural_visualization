"""Analyze and export validated AlphaFold Server protein-complex inputs."""

from dataclasses import dataclass
from hashlib import file_digest, sha256
from importlib.metadata import version
import json
from pathlib import Path, PurePosixPath
import platform
import re
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import pandas as pd
from tqdm.auto import tqdm

from src.complex_confidence import ATOM_PLDDT_MAX_DIFF, SUMMARY_PAE_MAX_DIFF, Confidence, parse_confidence
from src.complex_inputs import ModelFiles, _discover, bundle_fingerprint, digest, json_data, open_bundle
from src.complex_structure import ComplexStructure, parse_structure


SCHEMA = 1
TERMS_URL = 'https://alphafoldserver.com/output-terms'


@dataclass(frozen=True)
class ComplexModel:
    files: ModelFiles
    structure: ComplexStructure
    confidence: Confidence


@dataclass(frozen=True)
class ComplexAnalysis:
    input_path: Path
    models: tuple[ComplexModel, ...]
    inventory: list[dict]
    model_summary: pd.DataFrame
    chain_summary: pd.DataFrame
    token_mapping: pd.DataFrame
    validation: dict
    terms: bytes | None


def _chain_configuration(chains, chain_names, expected_accessions, uniprot_records):
    unknown = (set(chain_names) | set(expected_accessions)) - chains.keys()
    if unknown:
        raise ValueError(f'Unknown mmCIF label chain identifiers in configuration: {sorted(unknown)}.')
    verified = {}
    for chain, sequence in chains.items():
        name = chain_names.get(chain, chain)
        accession = expected_accessions.get(chain)
        if not isinstance(name, str) or not name.strip() or (accession is not None and (
                not isinstance(accession, str) or not accession.strip())):
            raise ValueError(f'Invalid configured name or accession for chain {chain}.')
        record = uniprot_records.get(accession)
        evidence = dict(display_name=name, expected_accession=accession, canonical_verified=False,
                        canonical_status='reference_unavailable' if accession else 'accession_not_requested',
                        canonical_reference_sha256=None)
        if record is not None:
            record = Path(record)
            payload = record.read_bytes()
            metadata = json_data(payload, record.name)
            if (not isinstance(metadata, dict) or metadata.get('primaryAccession') != accession
                    or not isinstance(metadata.get('sequence'), dict) or metadata['sequence'].get('value') != sequence):
                raise ValueError(f'Incorrect expected protein identity for chain {chain}: '
                                 f'the complete sequence does not match canonical {accession}.')
            evidence.update(canonical_verified=True, canonical_status='exact_canonical_match',
                            canonical_reference_sha256=sha256(payload).hexdigest())
        verified[chain] = evidence
    return verified


def _result_tables(models, verified):
    model_rows, chain_rows, token_rows = [], [], []
    for item in models:
        rank, structure, confidence = item.files.rank, item.structure, item.confidence
        summary = confidence.summary
        model_row = dict(model_id=f'model_{rank}', server_rank_index=rank,
                         structure_file=item.files.model, summary_file=item.files.summary_confidences,
                         full_confidence_file=item.files.full_data,
                         mmcif_model_id=(structure.metadata.get('_ma_model_list.model_id') or [None])[0],
                         mmcif_model_name=(structure.metadata.get('_ma_model_list.model_name') or [None])[0],
                         **{key: summary.get(key) for key in ('ptm', 'iptm', 'ranking_score', 'has_clash',
                                                             'fraction_disordered', 'num_recycles')})
        model_row['chain_pair_iptm_matrix'] = json.dumps(summary['chain_pair_iptm']) if 'chain_pair_iptm' in summary else None
        model_row['chain_pair_pae_min_matrix_A'] = json.dumps(summary['chain_pair_pae_min']) if 'chain_pair_pae_min' in summary else None
        model_row['summary_chain_order'] = json.dumps(confidence.summary_chains) if confidence.summary_chains else None
        indices = {chain: index for index, chain in enumerate(confidence.summary_chains)}
        for chain, sequence in structure.chains.items():
            idx = indices.get(chain)
            scores = {key: summary[key][idx] if idx is not None and key in summary else None
                      for key in ('chain_ptm', 'chain_iptm')}
            for key, value in scores.items():
                model_row[f'{key}[{chain}]'] = value
            for partner in structure.chains:
                if partner == chain:
                    continue
                for key in ('chain_pair_iptm', 'chain_pair_pae_min'):
                    name = f'{key}[{chain}->{partner}]' + ('_A' if key.endswith('pae_min') else '')
                    model_row[name] = summary[key][idx][indices[partner]] if idx is not None and key in summary else None
            residues = [r for r in structure.residues.values() if r.label_chain == chain]
            missing = [r.label_seq_id for r in residues if not r.observed]
            auth = sorted({r.auth_chain for r in residues if r.auth_chain is not None})
            chain_rows.append(dict(model_id=f'model_{rank}', label_chain=chain, auth_chain_ids=json.dumps(auth),
                                   entity_id=residues[0].entity_id, **verified[chain], submitted_length=len(sequence),
                                   submitted_sequence=sequence, observed_residues=len(sequence) - len(missing),
                                   missing_label_seq_ids=json.dumps(missing), submitted_sequence_verified=True,
                                   tokens=sum(res.label_chain == chain for res in confidence.token_residues), **scores))
        model_rows.append(model_row)
        for index, ((token_chain, token_res_id), res) in enumerate(zip(confidence.token_ids, confidence.token_residues, strict=True)):
            identity = verified[res.label_chain]
            token_rows.append(dict(model_id=f'model_{rank}', token_index=index, token_chain_id=token_chain,
                                   token_res_id=token_res_id, label_chain=res.label_chain, entity_id=res.entity_id,
                                   label_seq_id=res.label_seq_id, auth_chain=res.auth_chain, auth_seq_id=res.auth_seq_id,
                                   insertion_code=res.insertion_code, sequence_position=res.sequence_position,
                                   canonical_position=res.sequence_position if identity['canonical_verified'] else None,
                                   amino_acid=res.amino_acid, observed=res.observed))
    tokens = pd.DataFrame(token_rows).astype({'canonical_position': 'Int64'})
    return pd.DataFrame(model_rows), pd.DataFrame(chain_rows), tokens


def _template_metadata(names, read):
    paths = set(names)
    result = {}
    for name in names:
        if not name.endswith('_query_to_hit.json') or 'templates' not in PurePosixPath(name).parts:
            continue
        hits = json_data(read(name), name)
        if not isinstance(hits, list):
            raise ValueError(f'{name}: expected a list of Server template mappings.')
        records = []
        for hit in hits:
            if not isinstance(hit, dict) or not isinstance(hit.get('name'), str):
                raise ValueError(f'{name}: malformed template hit.')
            query, template = hit.get('queryIndices'), hit.get('templateIndices')
            target = PurePosixPath(name).parent / hit['name']
            if target.as_posix() not in paths or not isinstance(query, list) or not isinstance(template, list) or len(query) != len(template):
                raise ValueError(f'{name}: missing template structure or inconsistent template mapping.')
            records.append(dict(file=target.as_posix(), mapped_positions=len(query)))
        result[name] = records
    return result


def analyze_complex(input_path, *, chain_names=None, expected_accessions=None, uniprot_records=None,
                    progress=True) -> ComplexAnalysis:
    """Read each member once, validate all models, and retain unrounded confidence representations."""
    path = Path(input_path).resolve()
    archive_sha = digest(path) if path.is_file() else None
    inventory = []
    models = []
    try:
        with open_bundle(path) as (names, stream):
            def read(name):
                with stream(name) as member:
                    payload = member.read()
                inventory.append(dict(path=name, size_bytes=len(payload), sha256=sha256(payload).hexdigest()))
                return payload

            job = _discover(names, read)
            terms = read(job.terms) if job.terms else None
            templates = _template_metadata(names, read)
            chain_identity = None
            for files in tqdm(job.models, desc='Validating Server models', unit='model', disable=not progress):
                try:
                    structure = parse_structure(read(files.model).decode('utf-8-sig'), job.submitted)
                    summary = json_data(read(files.summary_confidences), files.summary_confidences)
                    full = json_data(read(files.full_data), files.full_data)
                    confidence = parse_confidence(summary, full, structure)
                    del full
                    signature = {(key, r.entity_id, r.amino_acid, r.sequence_position)
                                 for key, r in structure.residues.items()}
                    if chain_identity is not None and signature != chain_identity:
                        raise ValueError('Chain instances or polymer residue identities differ between ranked models.')
                    chain_identity = signature
                except (ValueError, UnicodeError, KeyError, TypeError, IndexError) as exc:
                    raise ValueError(f'Server model rank {files.rank}: {exc}') from exc
                models.append(ComplexModel(files, structure, confidence))

            known = {i['path'] for i in inventory}
            for name in names:
                if name not in known:
                    with stream(name) as member:
                        check = file_digest(member, 'sha256').hexdigest()
                        size = member.tell()
                    inventory.append(dict(path=name, size_bytes=size, sha256=check))
    except BadZipFile as exc:
        raise ValueError(f'Invalid or corrupted AlphaFold Server ZIP: {path.name}.') from exc
    if archive_sha is not None and digest(path) != archive_sha:
        raise ValueError('Input ZIP changed during validation.')
    inventory.sort(key=lambda row: row['path'])
    verified = _chain_configuration(models[0].structure.chains, chain_names or {}, expected_accessions or {}, uniprot_records or {})
    table, chains, tokens = _result_tables(models, verified)
    ranking = [model.confidence.summary.get('ranking_score') for model in models]
    present_ranking = [score for score in ranking if score is not None]
    if any(a < b for a, b in zip(present_ranking, present_ranking[1:])):
        raise ValueError('Ranking scores are inconsistent with the Server rank order. Check file associations.')
    report = dict(schema_version=SCHEMA, input_name=path.name, input_kind='zip' if archive_sha else 'directory',
                  archive_sha256=archive_sha, member_inventory_sha256=bundle_fingerprint(inventory),
                  job_request=job.request_name, job=job.request, bundled_terms=job.terms, terms_notice=TERMS_URL,
                  model_count=len(models), rank_basis='Zero-based rank in Server filenames; retained in original order.',
                  chain_identities=verified, msa_files=[n for n in names if n.endswith('.a3m')],
                  template_files=[n for n in names if 'templates' in PurePosixPath(n).parts],
                  template_mappings=templates,
                  model_grouping_note='A missing final rank cannot be inferred when the export omits an explicit count.',
                  atomic_mapping_note='File rank, ordered chain IDs and per-atom CIF pLDDT agreement corroborate the '
                                      'JSON row association. JSON has no atom IDs for an independent exact join.',
                  atom_plddt_max_abs_difference_limit=ATOM_PLDDT_MAX_DIFF,
                  summary_pae_quantization_tolerance_A=SUMMARY_PAE_MAX_DIFF,
                  models=[dict(rank=m.files.rank, token_count=len(m.confidence.token_ids),
                               pae_shape=list(m.confidence.pae.shape), atom_count=len(m.structure.atoms),
                               observed_residue_count=sum(r.observed for r in m.structure.residues.values()),
                               token_identifier_matches=m.confidence.token_identifier_matches,
                               atom_chain_identifier_matches=m.confidence.atom_chain_identifier_matches,
                               atom_plddt_max_abs_difference=m.confidence.atom_max_abs_diff,
                               missing_optional=m.confidence.missing_optional,
                               mmcif_metadata=m.structure.metadata) for m in models])
    return ComplexAnalysis(path, tuple(models), inventory, table, chains, tokens, report, terms)


def export_complex(analysis: ComplexAnalysis, run_id: str, runs_root='runs/alphafold3') -> Path:
    """Publish a fresh run atomically and verify identical output before allowing reuse."""
    if not isinstance(run_id, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', run_id):
        raise ValueError('Run ID may contain letters, numbers, underscores and hyphens.')
    directory = (Path(runs_root).resolve() / run_id)
    if directory.is_symlink() or directory.is_junction() or directory.resolve().is_relative_to(analysis.input_path):
        raise ValueError('Choose a run directory outside the original input directory.')
    report = analysis.validation
    source = Path(__file__).parent
    provenance = dict(schema_version=SCHEMA, run_id=run_id,
                      input_archive_sha256=report['archive_sha256'], input_inventory_sha256=report['member_inventory_sha256'],
                      validation_sha256=sha256(json.dumps(report, sort_keys=True, allow_nan=False).encode()).hexdigest(),
                      terms_notice=TERMS_URL, coordinate_modifications='none', python=platform.python_version(),
                      software={p: version(p) for p in ('biopython', 'numpy', 'pandas', 'tqdm')},
                      source_sha256={name: digest(source / name) for name in
                                     ('complex_inputs.py', 'complex_structure.py', 'complex_confidence.py', 'complex_workflow.py')})
    if directory.exists():
        manifest_path = directory / 'manifest.json'
        if manifest_path.is_symlink() or not manifest_path.is_file():
            raise FileExistsError(f'Run directory already exists without a manifest: {directory}. Choose a new run ID.')
        existing = json_data(manifest_path.read_bytes(), manifest_path.name)
        if not isinstance(existing, dict) or existing.get('provenance') != provenance:
            raise FileExistsError(f'Existing run has different provenance: {directory}. Choose a new run ID.')
        required = {'model_confidence.csv', 'chain_sequences.csv', 'token_mapping.csv', 'input_inventory.csv',
                    'validation.json'} | ({'terms_of_use.md'} if analysis.terms is not None else set())
        files = existing.get('sha256')
        if not isinstance(files, dict) or set(files) != required:
            raise ValueError('Existing run manifest has an unexpected artifact inventory.')
        for name, check in files.items():
            artifact = directory / name
            if artifact.is_symlink() or not artifact.is_file() or digest(artifact) != check:
                raise ValueError(f'Existing output failed checksum verification: {artifact}.')
        return directory

    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.af3_', dir=directory.parent) as temp:
        staging = Path(temp) / 'run'
        staging.mkdir()
        for name, table in (('model_confidence.csv', analysis.model_summary), ('chain_sequences.csv', analysis.chain_summary),
                            ('token_mapping.csv', analysis.token_mapping), ('input_inventory.csv', pd.DataFrame(analysis.inventory))):
            table.to_csv(staging / name, index=False, lineterminator='\n')
        if analysis.terms is not None:
            (staging / 'terms_of_use.md').write_bytes(analysis.terms)
        (staging / 'validation.json').write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False), encoding='utf-8')
        manifest = dict(provenance=provenance, sha256={p.name: digest(p) for p in sorted(staging.iterdir())})
        (staging / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding='utf-8')
        staging.rename(directory)
    return directory
