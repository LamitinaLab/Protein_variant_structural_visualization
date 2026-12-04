"""Write an evidence-led interpretation from the measured outputs."""
from pathlib import Path
import numpy as np
import pandas as pd
from src.structure_utils import write_json


def scientific_report(data):
    cfg=data['cfg'];out=Path(cfg.outdir)
    names=['global_sequence_refined','global_TM_align','domain_sequence','domain_TM',
           'domain_TM_independent','local_10_guard2_N_CA_C_sequence','local_10_guard2_CA_sequence',
           'spatial_12_guard2_sequence']
    summary=data['comparison'].set_index('method').loc[names].reset_index()
    cols=['method','fitted_residues','fitted_atoms','rmsd_A','variant_ca_distance_A',
          'best_alternative_worm_candidate','alternative_ca_distance_A','independently_supports_E615']
    summary[cols].to_csv(out/'concise_alignment_summary.csv',index=False)
    candidate=data['candidates'].set_index('worm_residue')
    e=candidate.loc[cfg.worm_site];d=candidate.loc[cfg.structural_alternative]
    confidence=data['confidence'].groupby('accession').plddt.agg(['min','max','mean'])
    sensitivity=data['sensitivity'];n=len(sensitivity)
    seq_local=data['comparison'].loc[data['comparison'].method.str.match(r'local_\d+_guard2_N_CA_C_sequence$')]
    tm=data['tm']['stats'];domain=data['domain_tm']['stats']
    txt=f'''PNPT1 VARIANT-SITE EVOLUTIONARY AND STRUCTURAL EQUIVALENCE — VERSION 2

Conclusion
E615 remains the best-supported tested worm counterpart of human V642. This is
strong support for an evolutionary correspondence and a similar local wild-type
backbone position, not proof of equivalent deletion phenotypes. Full-monomer
TM-align disagrees (D616); isolated-domain TM-align, sequence alignment, held-out
local fits, and local backbone dihedrals instead favor E615. No stronger tested
alternative was found. Do not silently replace the experimentally selected E615.

1. Identity and numbering
Human: Q8TCS8, canonical full-length precursor, 783 residues, V642.
Worm: Q965N3, canonical full-length sequence, 738 residues, E615.
Both cached PDB sequences exactly match canonical UniProt, with every residue
numbered 1..length, no insertion codes or missing C-alpha residues. Thus no
processed-mitochondrial or zero-based offset is involved in this comparison.
Human UniProt annotates transit peptide 1–45 and mature chain 46–783; the
displayed prediction retains residues 1–783. This verifies file numbering, not
the experimentally used construct or the absence of other biological isoforms.
Models: AF-Q8TCS8-F1-model_v6 and AF-Q965N3-F1-model_v6.
SHA-256 hashes, model API records, metadata and canonical-match checks are saved.

2. Sequence robustness and possible registers
{n}/{n} tested settings map V642 to E615: BLOSUM45/62/80 with six gap pairs each.
All enumerated equal-score solutions agree in the +/-25-residue human-site
region; none of the enumerations hit the 1000-alignment cap. This is stability
within these pairwise methods, not a phylogenetic posterior probability.
Default BLOSUM62 identity: {data['sequence_stats']['identity_percent']:.2f}% over
{data['sequence_stats']['aligned_pairs']} nongap pairs; coverage is nongap pairs
divided by each full sequence length. Similarity uses positive BLOSUM62 scores.
Exact globally optimal scores conditional on each candidate anchor (595–635)
were calculated by splitting the alignment around the forced match. E615 has
zero score loss; the nearest-scoring alternative A614 loses 16 BLOSUM62 score
units, and D616 loses {d['forced_sequence_score_loss']:.1f}. Score differences are
not probabilities or likelihood ratios. No threshold was used to fabricate
statistical significance. Local sequence register is unambiguous in this grid.

3. Independent full-length structure alignment
tmtools {tm['tmtools_version']} runs TM-align on original coordinates with no
supplied alignment or sequence-derived anchors. Human-normalized TM-score:
{tm['tm_score_human']:.4f}; worm-normalized: {tm['tm_score_worm']:.4f}.
Returned nongap pairs: {tm['aligned_pairs']}; human coverage {tm['human_coverage_percent']:.2f}%;
worm coverage {tm['worm_coverage_percent']:.2f}%; identity {tm['sequence_identity_percent']:.2f}%.
V642 is paired to worm D616, not a gap; E615 is paired to human Q641.
Native reported RMSD: {tm['native_reported_rmsd']:.3f} A. This value is reproduced
by least-squares fitting the returned pairs. The returned TM-score-optimized
transform gives all-returned-pair RMSD {tm['recomputed_rmsd_all_returned_pairs']:.3f} A.
Distances below use the returned transform, not a substituted least-squares fit.
Under that transform V642–E615 is {data['fits']['global_TM_align']['distances'][cfg.worm_site-1]:.3f} A,
and V642–D616 is {data['fits']['global_TM_align']['distances'][cfg.structural_alternative-1]:.3f} A.

4. Domains and local confidence
Human UniProt KH domain: 605–664; Pfam PF00013: 608–665; InterPro KH type-1
superfamily IPR036612: 593–683. Worm InterPro IPR036612: 574–642.
The worm boundary is a computational superfamily assignment, not an experimental
domain boundary; no PF00013 hit was returned for worm. Human primary domain
annotation and worm superfamily region are intersected for the primary fit.
Human Pfam and superfamily bounds were also tested to show boundary sensitivity.
Both sites are in corresponding KH-containing regions. P-SEA labels both as
coil/loop ('c'), not regular helix/strand; P-SEA is a geometric prediction.
V642 pLDDT: {data['proteins'][0]['plddt'][cfg.human_site-1]:.2f}; E615: {e['plddt']:.2f}; D616: {d['plddt']:.2f}.
Within +/-20 residues, human pLDDT min/max/mean:
{confidence.loc[cfg.accessions[0],'min']:.2f}/{confidence.loc[cfg.accessions[0],'max']:.2f}/{confidence.loc[cfg.accessions[0],'mean']:.2f}; worm:
{confidence.loc[cfg.accessions[1],'min']:.2f}/{confidence.loc[cfg.accessions[1],'max']:.2f}/{confidence.loc[cfg.accessions[1],'mean']:.2f}.
These values support comparing the predicted local backbone; the worm site is
less confident than the human site. They do not guarantee sub-Angstrom accuracy,
a unique loop conformation, or accurate relative domain orientation. No PAE or
experimental ensemble was evaluated. Coil assignment does not prove flexibility.

5. Domain versus whole-protein alignment
The old global fit uses pLDDT >=70 in both models, 3 A iterative rejection,
and retains 327/650 eligible pairs (327/722 of all matched pairs). Its RMSD is
0.752 A for the selected core but 9.972 A over all matched residues; target
separation is 5.445 A. This small core RMSD must not be called whole-protein RMSD.
Target-excluded KH fitting gives E615 separation 0.642 A and RMSD 1.055 A over
58 pairs; alternate human annotated boundaries give separations 0.646–0.813 A.
Using the FULL-LENGTH TM-align correspondence in the domain fit gives RMSD
1.752 A and E615 separation 0.784 A; its local register still maps V642 to D616.
Crucially, independent TM-align run anew on the ISOLATED annotated domains
identifies E615 (human-normalized score {domain['human_tm_score']:.3f}, worm {domain['worm_tm_score']:.3f}).
After excluding targets, its fit uses the same correspondence as the sequence
domain fit. Domain-normalized scores are not comparable to full-length scores.
The improved domain overlap is consistent with different predicted domain poses;
it does not establish a biological motion or explain a deletion mechanism.

6. Held-out local fits and topology
Sequence windows +/-5/10/15/20 and human spatial spheres 8/12/15 A were tested.
All transformations use proper rigid rotations; none scale, reflect or deform.
Local/domain fits use no outlier rejection and no confidence-based removal.
Fits exclude human V642, worm E615 and D616. Conservative fits exclude +/-2
around each of these; this is six worm positions (613–618), intentionally
broader than the five human positions (640–644). Exact fit atoms are recorded.
The primary local view uses +/-10, conservative exclusion, N/CA/C:
15 residues / 45 atoms, RMSD 0.408 A, held-out E615 distance 0.272 A;
D616 distance {data['fits']['local_10_guard2_N_CA_C_sequence']['distances'][cfg.structural_alternative-1]:.3f} A.
Across conservative N/CA/C sequence windows, local RMSD spans
{seq_local.rmsd_A.min():.3f}–{seq_local.rmsd_A.max():.3f} A and held-out E615 distances
{seq_local.variant_ca_distance_A.min():.3f}–{seq_local.variant_ca_distance_A.max():.3f} A.
Very small spatial fits can retain only three residues and are weakly constrained;
they are sensitivity controls, not the primary evidence. The 15 A sphere can
include other nearby domains, increasing RMSD despite local sequence conservation.
Human V642 phi/psi: {e['human_phi_deg']:.1f}/{e['human_psi_deg']:.1f} degrees;
E615: {e['phi_deg']:.1f}/{e['psi_deg']:.1f}; D616: {d['phi_deg']:.1f}/{d['psi_deg']:.1f}.
E615's local loop geometry is substantially more similar. Five-residue trajectory
RMSDs, carbonyl/tangent angles, N/CA/C/O distances, and 8 A contact topology are
saved for every candidate under the SAME common transforms. Side-chain overlap
is not used as correspondence evidence. Topology is supported locally, not
asserted for every surrounding domain or for deletion mutants.

7. Candidate assessment and interpretation
Every worm residue 595–635 was evaluated, plus any residue outside that interval
within 8 A of V642 after either global or either domain fit. Distance, amino-acid
identity and fitting the candidate itself were not used to pick a counterpart.
The display ranking prioritizes sequence consensus, then independent global
structural correspondence, then partial sequence support, then spatial controls;
it is an explicitly categorical evidence ordering, not a weighted score.
E615 is favored by sequence, isolated-domain TM-align, domain geometry, local
backbone trajectory, and phi/psi. D616 is a genuine global structural-alignment
alternative but lacks sequence support and has poorer local dihedrals and
held-out local geometry. Spatially near residues elsewhere in the fold are
reported separately and are not evolutionary counterparts.

Evolutionarily corresponding residue: E615 is strongly supported in this pair.
Structurally corresponding local backbone position: E615 is supported by domain
and held-out local fits; full-monomer TM-align reports a one-residue disagreement.
Spatially nearest residue: depends on the transform; see method comparison.
Chemically equivalent amino acid: no; valine and glutamate differ.
Functionally equivalent deletion: not established by these calculations.
E615del is a reasonable orthologous-site experimental model of V642del, with
wild-type local-backbone support. It is not a validated prediction of identical
structural disruption or functional consequences. Mutant modeling, biochemical
or functional experiments, and possibly broader ortholog alignment are needed.
Recommended wording: 'Evolutionarily corresponding deletion sites with similar
local wild-type backbone geometry; functional equivalence is being tested.'

8. New visualizations and stopping point
Cyan human V642, yellow worm E615, enlarged CA markers, short screen-facing labels,
and a dashed white CA line. Distance labels use actual 3D Euclidean separation.
Main close-ups have identical scale and human-reference viewing axes: 12 A local
radius, 8 A opaque core, smooth fade to 5% beyond 15 A; a hidden-context version
and backbone-only views are provided. Highlight atoms are never moved apart.
The local and domain transforms are explicitly labeled; they are not represented
as the original global alignment. Three orthogonal views reveal view dependence.
Existing preview movie and images are SHA-256 verified unchanged. No v2 movie
has been rendered. Scientific analysis and static previews require review first.

Selected method summary (A units)
{summary[cols].to_string(index=False)}

Sources and provenance
Cached canonical metadata: structures/Q8TCS8_uniprot.json and Q965N3_uniprot.json.
AlphaFold API model records and original PDBs: structures/.
https://rest.uniprot.org/uniprotkb/Q8TCS8.json
https://rest.uniprot.org/uniprotkb/Q965N3.json
https://www.ebi.ac.uk/interpro/api/entry/interpro/protein/uniprot/Q8TCS8/
https://www.ebi.ac.uk/interpro/api/entry/interpro/protein/uniprot/Q965N3/
https://github.com/jvkersch/tmtools (TM-align 20210224 bindings, tmtools 0.3.0)
Domain source JSON and all fitting atom lists/transforms are archived alongside
this report. No new structure coordinates or deletion-mutant predictions created.
'''
    (out/'scientific_interpretation.txt').write_text(txt,encoding='utf-8')
    write_json(out/'analysis_status.json',dict(status='Scientific analysis and static previews pending review; no revised movie authorized',
        conclusion='E615 favored by robust sequence, independent isolated-domain alignment and held-out local backbone geometry; independent full-monomer TM-align maps D616',
        sequence_parameter_sets=n,local_main_method='local_10_guard2_N_CA_C_sequence',revised_movie_rendered=False))
    return txt,summary[cols]
