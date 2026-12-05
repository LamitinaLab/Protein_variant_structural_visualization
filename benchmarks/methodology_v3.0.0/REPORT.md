# Methodology 3.0 provisional benchmark results

All runs used cached wild-type inputs in new directories. Original runs and archives
were preserved. No candidate target was reassigned, and no fitting method was
selected by RMSD. See `local_method_comparison.csv` for all 120 source/window rows
and each protein's `analysis/summary.json` for full iteration histories, evidence
dimensions, input checksums and methodology provenance.

## Comparable ±10 windows

Entries give retained residues; retention; bilateral left/right coverage; RMSD Å;
held-out target C-alpha separation Å. Values for rejected fits are diagnostic
survivors, not accepted structural evidence. A dash indicates no accepted final fit.

| Candidate | Sequence | TM-align | Consensus |
|---|---|---|---|
| PNPT1 V642/E615 | 15; 100%; 8/7; 0.408; 0.272 | 10; 71.4%; 3/7; 0.397; 0.145 | 10; 100%; 3/7; 0.397; 0.145 |
| WDR36 N299/N296 | 16; 100%; 8/8; 0.410; 0.738 | 16; 100%; 8/8; 0.410; 0.738 | 16; 100%; 8/8; 0.410; 0.738 |
| PDHA1 R378/R372 | rejected: 1 survivor; 6.25%; 1/0; — | 15; 93.75%; 8/7; 1.033; 0.430 | rejected: insufficient bilateral coverage before fitting |
| GEMIN5 H913/H1071 | rejected: insufficient eligible coverage | rejected: insufficient eligible coverage | rejected: insufficient eligible coverage |
| GEMIN5 S73/D64 | rejected: 5 survivors; 38.5%; — | 6; 54.5%; 2/4; 1.144; 8.163 | rejected: insufficient eligible coverage |
| GEMIN5 H162/Y175 | 14; 87.5%; 6/8; 0.307; 0.082 | 16; 100%; 8/8; 0.511; 0.417 | 14; 100%; 6/8; 0.307; 0.082 |
| GEMIN5 D210/D223 | rejected: insufficient bilateral/confidence-filtered coverage | rejected: insufficient bilateral/confidence-filtered coverage | rejected: insufficient bilateral/confidence-filtered coverage |
| GEMIN5 V611/V768 | rejected: 6 survivors; 50%; 6/0; — | 13; 92.9%; 8/5; 1.246; 1.341 | rejected: insufficient eligible coverage |

GEMIN5 G683 and L1068 map to sequence gaps. All three local methods explicitly
report unavailable target assignment at every window. Independent TM-align maps
G683 to 834; that is recorded separately and is not substituted as the target.

## Interpretation

- PDHA1: exact sequence agreement 18/18; independent structure agrees at R372;
  global target separation 0.932 Å; target pLDDT 98.56/94.19. Sequence-derived local
  fitting fails from downstream register discrepancies, but TM-align local fitting
  passes all four windows. At ±5 it retains 6 residues/18 atoms, 100%, 3/3 coverage,
  RMSD 0.421 Å, target 0.399 Å. Consensus has only one downstream eligible residue
  throughout, so fails the unchanged bilateral criterion. Positional approval and
  a separate explicit TM-align fit approval are now possible.
- H162/Y175: exact sequence agreement 18/18, independent structural agreement and
  valid results from all three sources support the candidate position. Histidine
  and tyrosine differ; positional equivalence does not require identity. Enumeration
  of primary optimal alignments reached its cap, which remains explicitly flagged.
- V611/V768: exact agreement 1/18, any non-gap mapping 10/18. TM-align agrees at
  768 and provides valid fits for ±10/15/20 (RMSDs 1.246/1.393/0.886 Å; targets
  1.341/0.993/0.911 Å). Sequence fits fail and consensus coverage is insufficient.
  This is a structurally plausible but sequence-unstable positional hypothesis,
  not an approved modeling target. TM-align-based fitting cannot independently
  validate the TM-align target assignment.
- S73/D64: a valid TM-align-derived flank fit still leaves an 8.163 Å held-out
  target separation at ±10, and independent TM-align instead assigns residue 67.
  Computational fit validity does not establish positional structural support.
- D210/D223 remains limited by confidence-filtered bilateral coverage and differs
  from the independent mapping (222). H913/H1071 has only 1/18 exact agreement,
  6/18 non-gap mappings and no independent structural target agreement.
- PNPT1 and WDR36 sequence-derived ±10 results are numerically unchanged from
  the previous revised method. PNPT1's whole-protein independent assignment is
  616, while the fixed candidate remains E615; this disagreement remains visible.

No biological equivalence or variant pathogenicity is inferred. No correspondences
or local fits in these benchmark runs have been approved automatically.

Validation: final regression pass: 81 tests passed in 78.80 seconds. Main notebook code cells
compile and stored outputs were preserved. New dependencies: none. Git changes
remain uncommitted.
