"""Independent alignment, exact held-out exclusions, and common-transform checks."""
from pathlib import Path
import json
import numpy as np
import pytest
from src.equivalence import EquivalenceConfig,run_equivalence


@pytest.fixture(scope='module')
def result(tmp_path_factory):
    out=tmp_path_factory.mktemp('equivalence')
    return run_equivalence(EquivalenceConfig(outdir=str(out)))


def test_independent_global_and_domain_correspondence_disagreement(result):
    assert result['tm']['stats']['worm_at_human_site']==616
    assert not result['tm']['stats']['human_site_aligned_to_gap']
    assert result['domain_tm']['stats']['worm_at_human_site']==615
    assert result['fits']['domain_TM_independent']['record']['independently_supports_E615']
    assert result['tm']['stats']['native_reported_rmsd']==pytest.approx(result['tm']['stats']['least_squares_rmsd_same_returned_pairs'],abs=1e-10)


def test_pairwise_sequence_robustness_and_exact_constrained_scores(result):
    assert len(result['sensitivity'])==18
    assert (result['sensitivity'].worm_at_human_site==615).all()
    assert (result['sensitivity'].local_optimal_registers==1).all()
    forced=result['forced'].set_index('worm_residue')
    assert forced.loc[615,'loss_from_unconstrained_optimum']==pytest.approx(0)
    assert forced.loc[616,'loss_from_unconstrained_optimum']==pytest.approx(24)


def test_targets_and_guards_are_held_out_and_no_local_outlier_rejection(result):
    for name,fit in result['fits'].items():
        guard=fit['record']['excluded_guard']
        if guard<0:continue
        pairs=fit['pairs']
        assert (np.abs(pairs[:,0]-641)>guard).all()
        assert (np.abs(pairs[:,1]-614)>guard).all()
        assert (np.abs(pairs[:,1]-615)>guard).all()
        assert fit['record']['outliers_removed']==0
    primary=result['fits']['local_10_guard2_N_CA_C_sequence']['record']
    assert primary['fitted_residues']==15 and primary['fitted_atoms']==45
    assert primary['variant_ca_distance_A']==pytest.approx(.272179,abs=1e-5)


def test_all_saved_matrices_apply_common_rigid_transforms(result):
    original=result['proteins'][1]['ca']
    for name,fit in result['fits'].items():
        saved=json.loads((Path(result['cfg'].outdir)/'transforms'/f'{name}.json').read_text())
        matrix=np.array(saved['matrix'])
        moved=(np.c_[original,np.ones(len(original))]@matrix.T)[:,:3]
        assert np.allclose(moved,original@fit['rotation']+fit['translation'])
        assert np.isclose(np.linalg.det(matrix[:3,:3]),1)
        # All candidate distances must use this exact common transform.
        expected=np.linalg.norm(moved-result['proteins'][0]['ca'][641],axis=1)
        assert np.allclose(expected,fit['distances'])


def test_topology_and_candidates_remain_separate_from_proximity(result):
    c=result['candidates'].set_index('worm_residue')
    assert set(range(595,636)).issubset(set(c.index))
    assert c.loc[615,'independent_domain_TM_support']
    assert not c.loc[616,'independent_domain_TM_support']
    assert c.loc[615,'phi_difference_deg']<2
    assert c.loc[616,'phi_difference_deg']>50
    assert c.loc[615,'sequence_parameter_support_fraction']==1
    assert c.loc[616,'sequence_parameter_support_fraction']==0
    assert result['candidates'].iloc[0].worm_residue==615
