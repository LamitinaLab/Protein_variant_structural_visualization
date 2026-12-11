"""Geometric interchain contacts for validated AlphaFold Server protein models."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from tqdm.auto import tqdm

from src.complex_structure import Atom, ComplexStructure, Residue
from src.complex_workflow import ComplexAnalysis, ComplexModel


CONTACT_DISTANCE_ANGSTROM = 5.0
ResidueKey = tuple[str, int]


def residue_key(residue: Residue) -> ResidueKey:
    return residue.label_chain, residue.label_seq_id


def is_heavy(atom: Atom) -> bool:
    return atom.element.upper() not in {'H', 'D', 'T'}


def ca_plddt(structure: ComplexStructure) -> dict[ResidueKey, float]:
    """Return directly associated mmCIF Cα pLDDT for observed Cα atoms."""
    return {residue_key(a.residue): a.cif_plddt for a in structure.atoms if a.name == 'CA'}


def token_indices(model: ComplexModel) -> dict[ResidueKey, int]:
    return {residue_key(res): i for i, res in enumerate(model.confidence.token_residues)}


def chain_label(chain: str, names: dict[str, str]) -> str:
    name = names.get(chain, chain)
    return f'{name} ({chain})' if name != chain else f'Chain {chain}'


def _threshold(value) -> float:
    try:
        threshold = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError('Contact distance must be a finite, positive number in Å.') from exc
    if isinstance(value, (bool, np.bool_)) or not np.isfinite(threshold) or threshold <= 0:
        raise ValueError('Contact distance must be a finite, positive number in Å.')
    return threshold


@dataclass(frozen=True)
class ResidueContact:
    atom_a: Atom
    atom_b: Atom
    distance_A: float


@dataclass(frozen=True)
class InterfaceContacts:
    pairs: tuple[ResidueContact, ...]
    residues_by_chain: dict[str, frozenset[ResidueKey]]

    def involving(self, key: ResidueKey) -> tuple[ResidueContact, ...]:
        """Orient contacts with the requested residue first, nearest contacts first."""
        contacts = []
        for contact in self.pairs:
            if residue_key(contact.atom_a.residue) == key:
                contacts.append(contact)
            elif residue_key(contact.atom_b.residue) == key:
                contacts.append(ResidueContact(contact.atom_b, contact.atom_a, contact.distance_A))
        return tuple(sorted(contacts, key=lambda contact: contact.distance_A))


def find_contacts(structure: ComplexStructure, distance_A: float = CONTACT_DISTANCE_ANGSTROM) -> InterfaceContacts:
    """Keep one minimum per interchain residue pair at Euclidean distance <= cutoff.

    Isotopes of hydrogen are excluded. At equal minima the first atom pair in
    mmCIF atom order wins. Atom and residue records retain their original Å frame.
    """
    cutoff = _threshold(distance_A)
    atoms = {chain: [] for chain in structure.chains}
    for atom in structure.atoms:
        if is_heavy(atom):
            atoms[atom.residue.label_chain].append(atom)
    coordinates = {chain: np.array([a.coordinates for a in records])
                   for chain, records in atoms.items() if records}
    trees = {chain: cKDTree(points) for chain, points in coordinates.items()}
    minima = {}
    reach = np.nextafter(cutoff, np.inf)
    for a, b in combinations(coordinates, 2):
        # Bound the temporary neighbor lists even for a large cutoff or chain.
        for start in range(0, len(atoms[a]), 512):
            batch = coordinates[a][start:start + 512]
            neighbors = trees[b].query_ball_point(batch, reach, return_sorted=True)
            for offset, candidates in enumerate(neighbors):
                if not candidates:
                    continue
                atom_a = atoms[a][start + offset]
                distances = np.linalg.norm(coordinates[b][candidates] - batch[offset], axis=1)
                for index, distance in zip(candidates, distances, strict=True):
                    if distance <= cutoff:
                        atom_b = atoms[b][index]
                        key = residue_key(atom_a.residue), residue_key(atom_b.residue)
                        previous = minima.get(key)
                        if previous is None or distance < previous.distance_A:
                            minima[key] = ResidueContact(atom_a, atom_b, float(distance))
    by_chain = defaultdict(set)
    for first, second in minima:
        by_chain[first[0]].add(first)
        by_chain[second[0]].add(second)
    return InterfaceContacts(tuple(minima[key] for key in sorted(minima)),
                             {chain: frozenset(by_chain[chain]) for chain in structure.chains})


class ComplexContacts:
    """Cache contact results per Server rank at the current distance threshold."""

    def __init__(self, analysis: ComplexAnalysis, distance_A: float = CONTACT_DISTANCE_ANGSTROM):
        self.analysis = analysis
        self.models = {model.files.rank: model for model in analysis.models}
        self.names = {c: item['display_name'] for c, item in analysis.validation['chain_identities'].items()}
        self._distance_A = _threshold(distance_A)
        self._results = {}

    @property
    def distance_A(self) -> float:
        return self._distance_A

    def set_threshold(self, distance_A: float):
        distance = _threshold(distance_A)
        if distance != self._distance_A:
            self._distance_A = distance
            self._results.clear()

    def model(self, rank: int) -> ComplexModel:
        if rank not in self.models:
            raise ValueError(f'Unknown Server rank {rank!r}. Available ranks: {list(self.models)}.')
        return self.models[rank]

    def result(self, rank: int) -> InterfaceContacts:
        model = self.model(rank)
        if rank not in self._results:
            self._results[rank] = find_contacts(model.structure, self.distance_A)
        return self._results[rank]

    def summary(self, *, progress: bool = False) -> pd.DataFrame:
        rows = []
        for rank in tqdm(self.models, desc='Measuring interchain contacts', unit='model', disable=not progress):
            result = self.result(rank)
            rows.append({'server_rank_index': rank, 'distance_cutoff_A': self.distance_A,
                         'contacting_residue_pairs': len(result.pairs), **{
                             f'interface_residues[{chain}]': len(keys)
                             for chain, keys in result.residues_by_chain.items()}})
        return pd.DataFrame(rows)

    def describe_residue(self, residue: Residue) -> str:
        chain, label = residue_key(residue)
        identity = self.analysis.validation['chain_identities'][chain]
        if identity['canonical_verified']:
            position = f"{identity['expected_accession']} {residue.amino_acid}{residue.sequence_position}"
        else:
            position = f'submitted {residue.amino_acid}{residue.sequence_position}'
        return f'{chain_label(chain, self.names)} {position} [label {label}]'

    def table(self, rank: int, target: ResidueKey | None = None) -> pd.DataFrame:
        """Identify both residues, minimum-distance atoms, Cα confidence, and directed PAE."""
        model = self.model(rank)
        result = self.result(rank)
        if target is not None and target not in model.structure.residues:
            raise ValueError(f'Unknown target label chain and label residue ID: {target!r}.')
        contacts = result.pairs if target is None else result.involving(target)
        tokens = token_indices(model)
        plddt = ca_plddt(model.structure)
        identities = self.analysis.validation['chain_identities']
        fields = ('protein', 'label_chain', 'label_seq_id', 'entity_id', 'auth_chain', 'auth_seq_id',
                  'insertion_code', 'amino_acid', 'sequence_position', 'expected_accession', 'canonical_position',
                  'atom_id', 'atom_name', 'auth_atom_name', 'x_A', 'y_A', 'z_A', 'ca_plddt')
        rows = []
        for contact in contacts:
            row = {'server_rank_index': rank, 'distance_cutoff_A': self.distance_A,
                   'distance_A': contact.distance_A}
            for side, atom in [('a', contact.atom_a), ('b', contact.atom_b)]:
                residue = atom.residue
                identity = identities[residue.label_chain]
                values = (identity['display_name'], residue.label_chain, residue.label_seq_id, residue.entity_id,
                          residue.auth_chain, residue.auth_seq_id, residue.insertion_code, residue.amino_acid,
                          residue.sequence_position, identity['expected_accession'],
                          residue.sequence_position if identity['canonical_verified'] else None,
                          atom.atom_id, atom.name, atom.auth_name, *atom.coordinates, plddt.get(residue_key(residue)))
                row.update({f'{side}_{field}': value for field, value in zip(fields, values, strict=True)})
            i, j = (tokens[residue_key(atom.residue)] for atom in (contact.atom_a, contact.atom_b))
            row.update(pae_align_a_score_b_A=model.confidence.pae[i, j],
                       pae_align_b_score_a_A=model.confidence.pae[j, i])
            rows.append(row)
        columns = ['server_rank_index', 'distance_cutoff_A', 'distance_A',
                   *(f'{side}_{field}' for side in ('a', 'b') for field in fields),
                   'pae_align_a_score_b_A', 'pae_align_b_score_a_A']
        return pd.DataFrame(rows, columns=columns).astype({'a_canonical_position': 'Int64',
                                                           'b_canonical_position': 'Int64'})
