"""Explicit chain, polymer, residue, and atom identities for Server mmCIF models."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from io import StringIO

from Bio.Data.PDBData import protein_letters_3to1
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
import numpy as np


@dataclass(frozen=True)
class Residue:
    label_chain: str
    entity_id: str
    label_seq_id: int
    amino_acid: str
    sequence_position: int
    auth_chain: str | None = None
    auth_seq_id: str | None = None
    insertion_code: str | None = None
    observed: bool = False


@dataclass(frozen=True)
class Atom:
    atom_id: str
    residue: Residue
    name: str
    auth_name: str | None
    element: str
    coordinates: tuple[float, float, float]
    cif_plddt: float


@dataclass(frozen=True)
class ComplexStructure:
    chains: dict[str, str]
    residues: dict[tuple[str, int], Residue]
    atoms: tuple[Atom, ...]
    metadata: dict


def rows(cif, prefix, fields, optional=()):
    keys = [f'{prefix}.{field}' for field in fields]
    for key in keys:
        if key not in cif or not len(cif[key]):
            raise ValueError(f'mmCIF lacks required column {key}.')
    length = len(cif[keys[0]])
    columns = [cif[key] for key in keys] + [cif.get(f'{prefix}.{f}', [None] * length) for f in optional]
    if any(len(col) != length for col in columns):
        raise ValueError(f'Inconsistent column lengths in {prefix}.')
    return zip(*columns, strict=True)


def _unique(pairs, kind):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Ambiguous mmCIF {kind}: {key!r}.')
        result[key] = value
    return result


def _optional(value):
    return None if value in ('?', '.', '') else value


def _integer(value):
    try:
        return int(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f'Invalid mmCIF residue identifier: {value!r}.') from exc


def _validate_author(residues):
    seen = set()
    for residue in residues.values():
        if residue.auth_chain is None or residue.auth_seq_id is None:
            continue
        key = (residue.auth_chain, residue.auth_seq_id, residue.insertion_code)
        if key in seen:
            raise ValueError(f'Ambiguous author residue mapping: {key!r}.')
        seen.add(key)


def parse_structure(text: str, submitted: tuple[str, ...]) -> ComplexStructure:
    """Use label IDs as keys and preserve author numbers and insertion codes separately."""
    cif = MMCIF2Dict(StringIO(text))
    asym = _unique(rows(cif, '_struct_asym', ('id', 'entity_id')), 'chain identity')
    types = _unique(rows(cif, '_entity_poly', ('entity_id', 'type')), 'entity type')
    if set(asym.values()) != set(types) or any(kind != 'polypeptide(L)' for kind in types.values()):
        raise ValueError('Unsupported mmCIF entity. Only standard L-protein polymers are supported.')
    entities = defaultdict(dict)
    for entity, number, monomer in rows(cif, '_entity_poly_seq', ('entity_id', 'num', 'mon_id')):
        number = _integer(number)
        if entity not in types or number in entities[entity]:
            raise ValueError(f'Ambiguous polymer residue for entity {entity}, position {number}.')
        if monomer not in protein_letters_3to1:
            raise ValueError(f'Unsupported polymer residue: {monomer}.')
        entities[entity][number] = monomer
    if set(entities) != set(types):
        raise ValueError('Missing mmCIF polymer sequences.')
    sequences = {entity: ''.join(protein_letters_3to1[mon] for _, mon in sorted(positions.items()))
                 for entity, positions in entities.items()}
    chains = {chain: sequences[entity] for chain, entity in asym.items()}
    if Counter(chains.values()) != Counter(submitted):
        raise ValueError('Submitted protein sequences or copy counts differ from the complete mmCIF polymer sequences.')
    residues = {(chain, number): Residue(chain, entity, number, protein_letters_3to1[monomer], position)
                for chain, entity in asym.items()
                for position, (number, monomer) in enumerate(sorted(entities[entity].items()), 1)}
    if '_pdbx_poly_seq_scheme.asym_id' in cif:
        scheme_columns = ('asym_id', 'entity_id', 'seq_id', 'mon_id')
        scheme_optional = ('pdb_strand_id', 'auth_seq_num', 'pdb_ins_code')
        seen = set()
        for chain, entity, number, monomer, auth_chain, auth_seq, ins in rows(
                cif, '_pdbx_poly_seq_scheme', scheme_columns, scheme_optional):
            key = chain, _integer(number)
            if key in seen or key not in residues or residues[key].entity_id != entity or entities[entity][key[1]] != monomer:
                raise ValueError(f'Ambiguous or inconsistent polymer scheme: {key!r}.')
            residues[key] = replace(residues[key], auth_chain=_optional(auth_chain),
                                    auth_seq_id=_optional(auth_seq), insertion_code=_optional(ins))
            seen.add(key)

    columns = ('group_PDB', 'id', 'label_asym_id', 'label_entity_id', 'label_seq_id', 'label_comp_id',
               'label_atom_id', 'type_symbol', 'Cartn_x', 'Cartn_y', 'Cartn_z', 'B_iso_or_equiv')
    optional = ('auth_asym_id', 'auth_seq_id', 'pdbx_PDB_ins_code', 'auth_atom_id',
                'label_alt_id', 'pdbx_PDB_model_num', 'auth_comp_id')
    atoms, atom_ids, atom_keys = [], set(), set()
    model_numbers = set()
    for row in rows(cif, '_atom_site', columns, optional):
        (group, atom_id, chain, entity, number, monomer, name, element, x, y, z, plddt,
         auth_chain, auth_seq, ins, auth_name, alt, model, auth_comp) = row
        model_numbers.add(_optional(model))
        if (group != 'ATOM' or _optional(alt) is not None or len(model_numbers) > 1
                or _optional(element) is None or _optional(name) is None or _optional(atom_id) is None):
            raise ValueError('Unsupported atom record. Expected one standard protein model without alternate conformers.')
        key = chain, _integer(number)
        current = residues.get(key)
        if (current is None or current.entity_id != entity or entities[entity][key[1]] != monomer
                or _optional(auth_comp) not in (None, monomer)):
            raise ValueError(f'Unexpected observed residue or polymer sequence discrepancy: {key!r}.')
        if atom_id in atom_ids or (key, name) in atom_keys:
            raise ValueError(f'Duplicate atom identity: {atom_id!r} at {key!r}.')
        atom_ids.add(atom_id)
        atom_keys.add((key, name))
        observed = tuple(_optional(v) for v in (auth_chain, auth_seq, ins))
        known = (current.auth_chain, current.auth_seq_id, current.insertion_code)
        if any(a is not None and b is not None and a != b for a, b in zip(observed, known)):
            raise ValueError(f'Inconsistent author residue mapping: {key!r}.')
        author = tuple(a if a is not None else b for a, b in zip(observed, known))
        if current.observed and author != known:
            raise ValueError(f'Inconsistent author identifiers among atoms: {key!r}.')
        if not current.observed:
            current = replace(current, auth_chain=author[0], auth_seq_id=author[1], insertion_code=author[2], observed=True)
            residues[key] = current
        coords = (float(x), float(y), float(z))
        plddt = float(plddt)
        if not np.isfinite(coords).all() or not 0 <= plddt <= 100:
            raise ValueError(f'Invalid coordinates or structural pLDDT at atom {atom_id}.')
        atoms.append(Atom(atom_id, current, name, _optional(auth_name), element, coords, plddt))
    _validate_author(residues)
    metadata = {key: value for key, value in cif.items() if key == 'data_' or key.startswith(
        ('_ma_model_list.', '_ma_protocol_step.', '_ma_data_ref_db.', '_ma_qa_metric_global.',
         '_pdbx_data_usage.', '_software.'))}
    metadata['_atom_site.pdbx_PDB_model_num'] = list(model_numbers)
    return ComplexStructure(chains, residues, tuple(atoms), metadata)
