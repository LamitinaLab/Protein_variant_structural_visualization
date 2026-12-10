"""Reference values and categorical chemistry conventions."""

import numpy as np
import pandas as pd
import pyvista as pv

from src.surface_chemistry import CHEMISTRY_FIELDS, annotate_residues, annotate_vertices


def test_standard_residue_reference_table_and_unsupported_values():
    letters = list('ACDEFGHIKLMNPQRSTVWY') + ['X', 'U', 'MSE', None]
    residues = annotate_residues(pd.DataFrame({'amino_acid': letters}))
    expected = [1.8, 2.5, -3.5, -3.5, 2.8, -0.4, -3.2, 4.5, -3.9, 3.8, 1.9, -3.5,
                -1.6, -3.5, -4.5, -0.8, -0.7, 4.2, -0.9, -1.3]
    np.testing.assert_array_equal(residues[CHEMISTRY_FIELDS[0]][:20], expected)
    assert set(residues.amino_acid[residues.polarity == 'polar']) == set('CDEHKNQRSTY')
    assert set(residues.amino_acid[residues.polarity == 'nonpolar']) == set('AFGILMPVW')
    charge = residues.groupby('nominal_side_chain_charge').amino_acid.agg(set)
    assert charge['negative'] == {'D', 'E'}
    assert charge['positive'] == {'K', 'R'}
    assert charge['conditional'] == {'H'}
    assert charge['neutral'] == set('ACFGILMNPQSTVWY')
    assert set(residues.amino_acid[20:].dropna()) == {'X', 'U', 'MSE'}
    assert (residues.nominal_side_chain_charge[20:] == 'unsupported').all()
    assert residues[CHEMISTRY_FIELDS[0]][20:].isna().all()
    assert (residues.polarity[20:] == 'unsupported').all()


def test_vertex_annotations_follow_primary_owner_and_keep_ambiguity():
    mesh = pv.PolyData(np.eye(3), [3, 0, 1, 2])
    mesh['canonical_residue'] = [2, 1, 2]
    mesh['ambiguous_residue'] = np.array([True, False, False])
    mesh['atom_candidate_count'] = [3, 1, 1]
    table = annotate_residues(pd.DataFrame({'canonical_residue': [1, 2], 'amino_acid': ['X', 'H']}))
    annotate_vertices(mesh, table)
    np.testing.assert_array_equal(mesh[CHEMISTRY_FIELDS[0]], [-3.2, np.nan, -3.2])
    np.testing.assert_array_equal(mesh['ambiguous_residue'], [True, False, False])
    np.testing.assert_array_equal(mesh['atom_candidate_count'], [3, 1, 1])
    for field in CHEMISTRY_FIELDS[1:]:
        labels = mesh.field_data[f'{field}_labels']
        assert list(labels[mesh[field]]) == [table[field][1], 'unsupported', table[field][1]]
