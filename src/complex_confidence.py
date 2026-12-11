"""Validate AlphaFold Server confidence and resolve token and atom associations."""

from dataclasses import dataclass

import numpy as np

from src.complex_structure import ComplexStructure, Residue


SUMMARY_FIELDS = ('ptm', 'iptm', 'chain_ptm', 'chain_iptm', 'chain_pair_iptm',
                  'chain_pair_pae_min', 'ranking_score', 'has_clash', 'fraction_disordered', 'num_recycles')
# Observed Server v3 CIF/JSON representations differ at the 0.1 pLDDT level.
# This is a file-association check and does not reconcile or overwrite either value.
ATOM_PLDDT_MAX_DIFF = 0.10
# Full PAE is serialized to 0.1 A and summary minima to 0.01 A in this format.
SUMMARY_PAE_MAX_DIFF = 0.055


@dataclass(frozen=True)
class Confidence:
    summary: dict
    summary_chains: tuple[str, ...]
    token_ids: tuple[tuple[str, int], ...]
    token_residues: tuple[Residue, ...]
    token_identifier_matches: tuple[str, ...]
    pae: np.ndarray
    contact_probs: np.ndarray | None
    atom_chain_ids: tuple[str, ...]
    atom_plddts: np.ndarray
    atom_chain_identifier_matches: tuple[str, ...]
    atom_max_abs_diff: float
    missing_optional: tuple[str, ...]


def _array(value, shape, key, lower=0, upper=None):
    try:
        array = np.asarray(value)
        if array.dtype.kind not in 'iuf' or array.shape != shape:
            raise ValueError('invalid number type or dimensions')
        array = array.astype(float, copy=False)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f'{key} must be a numeric array of shape {shape}.') from exc
    if (not np.isfinite(array).all() or (array < lower).any()
            or (upper is not None and (array > upper).any())):
        raise ValueError(f'{key} contains a nonfinite or out-of-range value.')
    array.flags.writeable = False
    return array


def _chain_ids(raw, count, key):
    if (not isinstance(raw, list) or len(raw) != count
            or any(not isinstance(i, str) or not i or i in ('.', '?') for i in raw)):
        raise ValueError(f'{key} must have {count} known chain identifiers.')
    return tuple(raw)


def _tokens(structure, chain_ids, residue_ids):
    identities = tuple(zip(chain_ids, residue_ids, strict=True))
    if len(set(identities)) != len(identities):
        raise ValueError('Duplicate or ambiguous confidence token identifiers.')
    candidates = {}
    for chain in ('label_chain', 'auth_chain'):
        for number in ('label_seq_id', 'auth_seq_id'):
            by_key = {}
            for residue in structure.residues.values():
                chain_id, raw = getattr(residue, chain), getattr(residue, number)
                if chain_id is None or raw is None or not str(raw).lstrip('-').isdigit():
                    break
                key = chain_id, int(raw)
                if key in by_key:
                    break
                by_key[key] = residue
            else:
                if set(by_key) == set(identities):
                    candidates[f'{chain}/{number}'] = tuple(by_key[key] for key in identities)
    if not candidates:
        raise ValueError('Token identities do not cover the mmCIF polymer residues one-to-one. '
                         'Check chain IDs, residue numbering, and unsupported token types.')
    if len(set(candidates.values())) > 1:
        raise ValueError('Ambiguous token mapping: label and author identifiers imply different residues.')
    return identities, next(iter(candidates.values())), tuple(candidates)


def parse_confidence(summary: dict, full: dict, structure: ComplexStructure) -> Confidence:
    if not isinstance(summary, dict) or not isinstance(full, dict) or not any(k in summary for k in SUMMARY_FIELDS):
        raise ValueError('Expected summary confidence and full confidence JSON objects.')
    missing = [f'summary.{key}' for key in ('chain_ids', *SUMMARY_FIELDS) if key not in summary]
    ordered_chains = ()
    if 'chain_ids' in summary:
        ordered_chains = _chain_ids(summary['chain_ids'], len(structure.chains), 'summary.chain_ids')
        if len(set(ordered_chains)) != len(ordered_chains) or set(ordered_chains) != set(structure.chains):
            raise ValueError('Summary chain IDs do not match the mmCIF label chain instances.')
    for key in ('ptm', 'iptm', 'fraction_disordered'):
        if key in summary:
            _array(summary[key], (), key, upper=1)
    if 'ranking_score' in summary:
        _array(summary['ranking_score'], (), 'ranking_score', lower=-100, upper=1.5)
    if 'num_recycles' in summary:
        count = float(_array(summary['num_recycles'], (), 'num_recycles'))
        if not count.is_integer():
            raise ValueError('num_recycles must be an integer count.')
    if 'has_clash' in summary and (type(summary['has_clash']) not in (bool, int, float)
                                 or summary['has_clash'] not in (0, 1)):
        raise ValueError('has_clash must be a boolean or numeric 0/1 flag.')
    for key in ('chain_ptm', 'chain_iptm', 'chain_pair_iptm', 'chain_pair_pae_min'):
        if key in summary:
            if not ordered_chains:
                raise ValueError(f'{key} requires explicit summary.chain_ids.')
            shape = (len(ordered_chains),) * (2 if key.startswith('chain_pair_') else 1)
            _array(summary[key], shape, key, upper=None if key == 'chain_pair_pae_min' else 1)

    n = len(structure.residues)
    token_chains = _chain_ids(full.get('token_chain_ids'), n, 'token_chain_ids')
    token_numbers = full.get('token_res_ids')
    if (not isinstance(token_numbers, list) or len(token_numbers) != n
            or any(type(number) is not int for number in token_numbers)):
        raise ValueError('token_res_ids must contain one integer identifier per protein residue.')
    ids, residues, schemes = _tokens(structure, token_chains, token_numbers)
    pae = _array(full.get('pae'), (n, n), 'pae')
    probabilities = None
    if 'contact_probs' in full:
        probabilities = _array(full['contact_probs'], (n, n), 'contact_probs', upper=1)
    else:
        missing.append('full_data.contact_probs')
    if 'chain_pair_pae_min' in summary:
        by_chain = {chain: [i for i, res in enumerate(residues) if res.label_chain == chain]
                    for chain in ordered_chains}
        for i, chain_a in enumerate(ordered_chains):
            for j, chain_b in enumerate(ordered_chains):
                full_min = pae[np.ix_(by_chain[chain_a], by_chain[chain_b])].min()
                if abs(full_min - summary['chain_pair_pae_min'][i][j]) > SUMMARY_PAE_MAX_DIFF + 1e-9:
                    raise ValueError(f'Mismatched summary/full data: minimum PAE for {chain_a}→{chain_b} disagrees.')

    atom_chains = _chain_ids(full.get('atom_chain_ids'), len(structure.atoms), 'atom_chain_ids')
    atom_plddts = _array(full.get('atom_plddts'), (len(structure.atoms),), 'atom_plddts', upper=100)
    atom_matches = tuple(kind for kind in ('label_chain', 'auth_chain')
                         if tuple(getattr(atom.residue, kind) for atom in structure.atoms) == atom_chains)
    delta = float(np.abs(np.asarray([a.cif_plddt for a in structure.atoms]) - atom_plddts).max())
    if not atom_matches or delta > ATOM_PLDDT_MAX_DIFF + 1e-9:
        raise ValueError(f'Mismatched mmCIF/full data: cannot validate atomic pLDDT order '
                         f'(chain order agrees={bool(atom_matches)}, max difference={delta:.3f}).')
    return Confidence(summary, ordered_chains, ids, residues, schemes, pae, probabilities,
                      atom_chains, atom_plddts, atom_matches, delta, tuple(missing))
