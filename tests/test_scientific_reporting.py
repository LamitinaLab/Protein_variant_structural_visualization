"""Presentation summaries preserve missing data and separate evidence dimensions."""
import copy
import json
from pathlib import Path
import pytest
import pandas as pd
import sys
from src.scientific_reporting import (evidence_tables,local_tables,summary_markdown,
    alignment_description,available_alignments,recorded_approvals)
from src.workflow import review_science

@pytest.mark.parametrize('jinja_available',[True,False])
def test_actual_notebook_display_with_and_without_jinja(monkeypatch,jinja_available):
    from src.scientific_reporting import display_tables
    from IPython.display import Markdown
    frame=pd.DataFrame({'Site':['R378','Unavailable'],'Distance':[.39935719792614993,None]})
    original=frame.copy(deep=True);displayed=[];html=[]
    if not jinja_available:
        # Exercise pandas' real optional-dependency check, including its
        # AttributeError behavior; do not mock DataFrame.style itself.
        monkeypatch.setitem(sys.modules,'jinja2',None)
    def notebook_display(obj):
        displayed.append(obj)
        if not isinstance(obj,Markdown):html.append(obj._repr_html_())
    monkeypatch.setattr('IPython.display.display',notebook_display)
    display_tables({'Structural evidence':frame})
    assert len(displayed)==2 and isinstance(displayed[0],Markdown)
    assert displayed[0].data=='### Structural evidence'
    assert 'R378' in html[0] and 'Unavailable' in html[0]
    if jinja_available:
        from pandas.io.formats.style import Styler
        assert isinstance(displayed[1],Styler)
        assert 'overflow-wrap: anywhere' in html[0]
    else:
        assert displayed[1] is frame
    pd.testing.assert_frame_equal(frame,original)

def site(position=10,model=12):
    fit=dict(window=5,valid=True,retained_residues=6,retention_fraction=1.,
        retained_flank_left=3,retained_flank_right=3,final_rmsd_A=.42,held_out_target_CA_distance_A=.4)
    return dict(human_site=position,human_aa='H',model_site=model,model_aa='Y' if model else None,
        identity_conserved=False if model else None,sequence_and_structure_agree=bool(model),
        sensitivity_exact_support=18,sensitivity_non_gap_support=18,sensitivity_settings=18,
        global_CA_distance_A=.93 if model else None,plddt={'human':95.,'model':94. if model else None},
        modeling_suitability='requires_biological_review_not_established',
        local_methods={s:[copy.deepcopy(fit)] for s in ['sequence','tm_align','consensus']},
        variant_notations=['H10R'],model_variant_notations=[],status='candidate' if model else 'unresolved')

@pytest.mark.parametrize('case',['resolved','mixed','all_unresolved','nonconserved','gap'])
def test_reports_handle_missing_and_nonidentical_evidence(case,tmp_path,capsys):
    s=site()
    if case in ('all_unresolved','gap'):
        s=site(model=None)
        for rows in s['local_methods'].values():
            rows[0].update(valid=False,retained_residues=None,retention_fraction=None,
                retained_flank_left=None,retained_flank_right=None,final_rmsd_A=None,
                held_out_target_CA_distance_A=None,rejection_reason='No target assignment')
    summary={'sites':[s,site(20,None)] if case=='mixed' else [s],'limitations':['Predicted wild-type models.']}
    before=json.dumps(summary,sort_keys=True)
    text=summary_markdown(summary)
    assert 'TM-align-derived' in text and 'Consensus' in text and 'not independent validation' in text
    assert 'local_methods' not in text and 'Biological modeling suitability' in text
    assert 'No' in text if case=='nonconserved' else True
    if case in ('gap','all_unresolved'):assert 'Unavailable' in text and '| 0.000 |' not in text
    assert max(len(f.columns) for f in evidence_tables(summary).values())<=5
    for table in local_tables(s).values():assert len(table.columns)<=6
    (tmp_path/'analysis').mkdir();(tmp_path/'analysis/summary.json').write_text(json.dumps(summary))
    assert review_science(tmp_path)==summary
    assert json.dumps(summary,sort_keys=True)==before

def test_alignment_descriptions_and_recorded_approval_display(tmp_path):
    assert alignment_description('local:tm_align:5')=='Local TM-align-derived superposition (±5 residues)'
    assert 'Sequence-derived' in alignment_description('local:sequence:10')
    assert 'Consensus' in alignment_description('local:consensus:15')
    assert 'No approvals recorded' in recorded_approvals(tmp_path).to_string()
    (tmp_path/'analysis').mkdir();s=site()
    (tmp_path/'analysis/summary.json').write_text(json.dumps({'sites':[s]}))
    table=available_alignments(tmp_path)
    assert 'local:tm_align:5' in table['Identifier'].tolist()
    assert set(table['Valid transform'])=={'No'}  # Fits alone cannot create a missing transform.

def test_sequence_fit_failure_does_not_hide_other_sources():
    s=site();s['local_methods']['sequence'][0].update(valid=False,rejection_reason='Insufficient coverage')
    tables=evidence_tables({'sites':[s]})
    evidence=tables['Local and domain evidence availability'].iloc[0]
    assert evidence['Sequence-derived valid windows']=='0'
    assert evidence['TM-align-derived valid windows']=='1'
    assert 'Insufficient coverage' in summary_markdown({'sites':[s]})
