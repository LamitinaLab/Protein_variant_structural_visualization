"""Sequence-based chemistry for the standard, unmodified amino acids.

Kyte–Doolittle values are from ExPASy ProtScale (doi:10.1016/0022-2836(82)90515-0).
Here polar means a polar or ionizable side-chain group, including the Cys thiol,
Tyr phenol, and His imidazole. Gly (side chain H) and Pro (aliphatic ring) are
nonpolar. This classification is independent of the sign of hydropathy.

Nominal charge uses conventional near-neutral side-chain categories. His is
conditional; Cys and Tyr are nominally neutral, with ionization possible under
other conditions. N- and C-terminal groups are excluded, as are modification,
disulfide, and local environment effects. See Grimsley et al., Protein Science
18:247–251 (2009), doi:10.1002/pro.19, for measured variability in protein pKa.
These labels describe residue identities. They give neither protonation states
nor atomic charges or electrostatic potential.
"""

import numpy as np
import pandas as pd


HYDROPATHY = dict(A=1.8, C=2.5, D=-3.5, E=-3.5, F=2.8, G=-0.4, H=-3.2,
                  I=4.5, K=-3.9, L=3.8, M=1.9, N=-3.5, P=-1.6, Q=-3.5,
                  R=-4.5, S=-0.8, T=-0.7, V=4.2, W=-0.9, Y=-1.3)
POLAR = frozenset('CDEHKNQRSTY')
CHARGE = {**dict.fromkeys('DE', 'negative'), **dict.fromkeys('KR', 'positive'), 'H': 'conditional'}
POLARITY_LABELS = ('nonpolar', 'polar', 'unsupported')
CHARGE_LABELS = ('negative', 'neutral', 'positive', 'conditional', 'unsupported')
HYDROPATHY_FIELD = 'kyte_doolittle_hydropathy'
CHEMISTRY_FIELDS = (HYDROPATHY_FIELD, 'polarity', 'nominal_side_chain_charge')
CHEMISTRY_METHOD = 'standard_amino_acid_chemistry/1.0.0'
CHEMISTRY_PROVENANCE = dict(method=CHEMISTRY_METHOD, hydropathy='Kyte–Doolittle 1982',
                            polarity_labels=POLARITY_LABELS, charge_labels=CHARGE_LABELS,
                            convention='Near-neutral, unmodified side chains; histidine conditional; termini excluded',
                            unsupported='Missing hydropathy and explicit unsupported categories')


def annotate_residues(residues: pd.DataFrame) -> pd.DataFrame:
    """Append chemistry from one-letter residue identity, preserving existing columns."""
    amino_acids = residues['amino_acid']
    known = amino_acids.isin(HYDROPATHY)
    return residues.assign(**{
        HYDROPATHY_FIELD: amino_acids.map(HYDROPATHY),
        'polarity': np.where(known, np.where(amino_acids.isin(POLAR), 'polar', 'nonpolar'), 'unsupported'),
        'nominal_side_chain_charge': amino_acids.map(CHARGE).fillna('neutral').where(known, 'unsupported'),
    })


def annotate_vertices(mesh, residues: pd.DataFrame) -> None:
    """Transfer chemistry using the existing primary owner, retaining all ambiguity flags."""
    by_position = residues.set_index('canonical_residue')
    if not by_position.index.is_unique:
        raise ValueError('Surface chemistry requires unique canonical residue positions.')
    rows = by_position.loc[mesh.point_data['canonical_residue']]
    mesh.point_data[HYDROPATHY_FIELD] = rows[HYDROPATHY_FIELD].to_numpy(dtype=float)
    for field, labels in zip(CHEMISTRY_FIELDS[1:], (POLARITY_LABELS, CHARGE_LABELS)):
        codes = pd.Categorical(rows[field], categories=labels).codes
        if (codes < 0).any():
            raise ValueError(f'Unrecognized surface chemistry category in {field}.')
        mesh.point_data[field] = codes.astype(np.uint8)
        mesh.field_data[f'{field}_labels'] = list(labels)
    mesh.field_data['surface_chemistry_method'] = [CHEMISTRY_METHOD]
