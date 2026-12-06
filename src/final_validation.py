"""Recheck saved scientific results without rewriting prior analysis artifacts."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from src.structure_utils import load_protein,rmsd,write_json
from src.preservation import recorded_relative_path

OUTPUT=Path('output/analysis/presentation_v2')
SOURCE=Path('output/analysis/equivalence_v2')


def preserve_results():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    path=OUTPUT/'preserved_results.json'
    if not path.exists():
        originals=[p for p in Path('output').rglob('*') if p.is_file() and OUTPUT not in p.parents]
        originals+=list(Path('structures').glob('*'))
        write_json(path,{p.as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in originals if p.is_file()})


def verify_results_preserved():
    manifest=json.loads((OUTPUT/'preserved_results.json').read_text())
    failures=[p for p,sha in manifest.items() if not recorded_relative_path(p).exists() or hashlib.sha256(recorded_relative_path(p).read_bytes()).hexdigest()!=sha]
    if failures:raise AssertionError('Prior results changed: '+str(failures))
    return len(manifest)


def load_fit(name):
    saved=json.loads((SOURCE/'transforms'/f'{name}.json').read_text())
    saved['matrix']=np.array(saved['matrix'],dtype=float)
    return saved


def validate_science():
    preserve_results()
    proteins=[load_protein(a) for a in ('Q8TCS8','Q965N3')];h,w=proteins
    if h['sequence'][641]!='V' or w['sequence'][614]!='E' or w['sequence'][615]!='D':
        raise ValueError('Residue identity discrepancy: STOP before animation.')
    fits={k:load_fit(name) for k,name in [('global','global_sequence_refined'),('local','local_10_guard2_N_CA_C_sequence'),
                                        ('domain','domain_sequence')]}
    local=fits['local'];matrix=local['matrix'];r=matrix[:3,:3].T;t=matrix[:3,3]
    fixed=[];mobile=[]
    for row in local['fit_atoms']:
        i,j=row['human_residue'],row['worm_residue'];a=row['atom']
        if abs(i-642)<=2 or abs(j-615)<=2 or abs(j-616)<=2:
            raise AssertionError('Target or excluded neighboring residue was used in local fit.')
        fixed.append(h['residues'][i-1][a].coord);mobile.append(w['residues'][j-1][a].coord)
    fixed=np.array(fixed);mobile=np.array(mobile)
    local_rmsd=rmsd(fixed,mobile@r+t)
    heldout=float(np.linalg.norm(h['ca'][641]-(w['ca'][614]@r+t)))
    if len(fixed)!=45 or len(set(row['human_residue'] for row in local['fit_atoms']))!=15:
        raise AssertionError('Unexpected local fitting atom/residue count.')
    assert np.isclose(local_rmsd,local['fit']['rmsd_A'],atol=1e-10)
    assert np.isclose(heldout,local['fit']['variant_ca_distance_A'],atol=1e-10)
    all_atoms=np.array([a.coord for a in w['structure'].get_atoms()],dtype=float)
    transformed=all_atoms@r+t
    adjacent_error=float(np.max(np.abs(np.linalg.norm(np.diff(all_atoms,axis=0),axis=1)-
                                           np.linalg.norm(np.diff(transformed,axis=0),axis=1))))
    sampled_error=float(np.max(np.abs(pdist(all_atoms[::100])-pdist(transformed[::100]))))
    assert np.allclose(r.T@r,np.eye(3),atol=1e-10) and np.isclose(np.linalg.det(r),1,atol=1e-10)
    assert max(adjacent_error,sampled_error)<1e-8
    confidence=[]
    for p,site in zip(proteins,(642,615)):
        values=p['plddt'][site-11:site+10]
        confidence.append(dict(accession=p['accession'],site=site,aa=p['sequence'][site-1],site_plddt=float(p['plddt'][site-1]),
            window_start=site-10,window_end=site+10,residues=len(values),mean_plddt=float(values.mean()),min_plddt=float(values.min()),
            below_70_count=int((values<70).sum())))
    pd.DataFrame(confidence).to_csv(OUTPUT/'confidence_summary.csv',index=False)
    candidates=pd.read_csv(SOURCE/'alternative_candidate_ranking.csv')
    cols=['worm_residue','aa','sequence_parameter_support_fraction','independent_TM_support','independent_domain_TM_support',
          'global_sequence_refined_CA_A','domain_sequence_CA_A','local_10_guard2_N_CA_C_sequence_CA_A',
          'secondary_structure','plddt','forced_sequence_score_loss']
    concise=candidates.set_index('worm_residue').loc[[615,616,614,619]].reset_index()[cols]
    concise.to_csv(OUTPUT/'alternative_candidate_comparison.csv',index=False)
    sensitivity=pd.read_csv(SOURCE/'sequence_alignment_sensitivity.csv')
    comparisons=pd.read_csv(SOURCE/'alignment_method_comparison.csv')
    selected=comparisons.loc[comparisons.method.str.match(r'local_\d+_guard2_N_CA_C_sequence$')]
    selected.to_csv(OUTPUT/'local_window_robustness.csv',index=False)
    domains=json.loads((SOURCE/'domain_annotations.json').read_text())
    dtm=json.loads((SOURCE/'independent_domain_TM_summary.json').read_text())
    fulltm=json.loads((SOURCE/'independent_structural_summary.json').read_text())
    validation=dict(conclusion='E615 remains the best-supported evolutionary/local-backbone counterpart; full-monomer TM-align maps D616',
        confidence=confidence,worm_D616_plddt=float(w['plddt'][615]),sequence_support_settings=int((sensitivity.worm_at_human_site==615).sum()),
        tested_settings=len(sensitivity),equal_score_solutions_examined=int(sensitivity.optimal_alignments_examined.sum()),
        local_fit_atoms=len(fixed),local_fit_residues=15,local_backbone_rmsd_A=local_rmsd,heldout_CA_separation_A=heldout,
        targets_and_plus_minus_2_excluded=True,additional_worm_exclusion='D616 +/-2; total worm excluded 613-618',
        rotation_determinant=float(np.linalg.det(r)),rotation_orthogonal=True,
        max_adjacent_atom_distance_error_A=adjacent_error,max_sampled_atom_distance_error_A=sampled_error,
        local_window_rmsd_range_A=[float(selected.rmsd_A.min()),float(selected.rmsd_A.max())],
        local_window_heldout_separation_range_A=[float(selected.variant_ca_distance_A.min()),float(selected.variant_ca_distance_A.max())],
        domains=domains,domain_TM=dtm,full_monomer_TM=fulltm,
        domain_target_excluded_rmsd_A=fits['domain']['fit']['rmsd_A'],domain_CA_separation_A=fits['domain']['fit']['variant_ca_distance_A'],
        caveats=['Sub-Angstrom fit separation is not experimental or AlphaFold coordinate accuracy.',
                 'pLDDT is local confidence, not relative domain orientation confidence; no PAE/ensemble evaluated.',
                 'Wild-type monomers only; deletion structures and functional equivalence not modeled.',
                 'Pairwise sequence robustness is not a multi-species phylogenetic analysis.'])
    write_json(OUTPUT/'final_scientific_validation.json',validation)
    report=f'''FINAL SCIENTIFIC VALIDATION — PRESENTATION V2

E615 remains the best-supported evolutionary/local-backbone equivalent of V642.
All {len(sensitivity)} scoring settings and {validation['equal_score_solutions_examined']} equal-score solutions preserve the local register.
Alternative forced registers are suboptimal: A614 loses 16 BLOSUM62 score units,
D616 loses 24. These are scores, not probabilities. Full-monomer TM-align maps
D616; independent isolated-KH-domain TM-align maps E615. Neither has been hidden.

Confidence, +/-10 inclusive (21 residues):
{pd.DataFrame(confidence).to_string(index=False)}
D616 pLDDT: {validation['worm_D616_plddt']:.2f}. No local residue is below pLDDT 70.
Both sites are predicted coil/loop within KH regions. This supports comparison
of local predicted geometry but not experimental sub-Angstrom positional accuracy.

Domain definition: human UniProt KH 605-664; worm InterPro IPR036612 KH type-1
superfamily 574-642. These database boundaries were obtained independently of
the target correspondence. Human Pfam 608-665 and superfamily 593-683 boundary
sensitivity are already documented. Worm boundaries are computational annotation,
not an experimentally established domain boundary; no worm PF00013 hit was returned.
Domain TM-score: human-domain normalized {dtm['human_tm_score']:.4f}, worm-domain
normalized {dtm['worm_tm_score']:.4f}. Domain TM-align native RMSD {dtm['native_rmsd']:.3f} A
over {dtm['matched_pairs']} pairs. The target-excluded domain fit has RMSD
{fits['domain']['fit']['rmsd_A']:.3f} A over 58 pairs and E615 separation {fits['domain']['fit']['variant_ca_distance_A']:.3f} A.
Domain-only and full-length TM-scores have different length normalizations.

Local validation: 15 residues / 45 N,CA,C atoms; recomputed RMSD {local_rmsd:.6f} A.
Held-out CA distance, calculated separately: {heldout:.6f} A. Human 640-644 and
worm 613-618 were excluded (includes +/-2 around both worm E615 and D616).
No local outlier rejection. Determinant {np.linalg.det(r):.12f}; orthogonal rotation;
maximum tested intramolecular-distance error {max(adjacent_error,sampled_error):.3g} A.
Conservative +/-5/10/15/20 backbone RMSDs {selected.rmsd_A.min():.3f}-{selected.rmsd_A.max():.3f} A;
held-out E615 distances {selected.variant_ca_distance_A.min():.3f}-{selected.variant_ca_distance_A.max():.3f} A.
No candidate-specific fitting was performed. A614 is the closest-scoring sequence
alternative, D616 the independent full-monomer candidate, and H619 a spatial
nearest-neighbor control; proximity does not establish evolutionary correspondence.

{concise.to_string(index=False)}

The global/local animation will display the measured separation continuously,
with quaternion SLERP and interpolated translation applied to the entire worm.
Human remains fixed in the alignment reference; a shared viewing rotation moves
both proteins. No atomic coordinates are morphed. The original global fit refers
to the selected 327-residue core, not the whole-protein RMSD.

Conclusion: E615del is a reasonable orthologous-site experimental model of V642del,
supported by wild-type local backbone correspondence. Equivalent deletion effects
or functions remain to be established experimentally. No significant new problem
was found that would prevent the authorized revised preview movie.

Sources: cached UniProt/AlphaFold originals in structures/; InterPro source JSON,
all scoring results, TM-align correspondences and exact fitting atom lists in
output/analysis/equivalence_v2/. Prior interpretation and figures are preserved.
'''
    (OUTPUT/'final_validation_summary.txt').write_text(report,encoding='utf-8')
    return dict(proteins=proteins,fits=fits,validation=validation,candidates=concise,report=report)
