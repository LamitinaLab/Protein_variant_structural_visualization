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


def test_figure_validation_matrix_keeps_details_and_only_explains_failures(tmp_path,monkeypatch):
    import hashlib
    from PIL import Image
    from IPython.display import Markdown
    from src.scientific_reporting import display_figure_validation

    figures=tmp_path/'figures';figures.mkdir()
    png=figures/'overview.png';Image.new('RGB',(8,8),'green').save(png)
    pdf=figures/'sequence.pdf';pdf.write_bytes(b'too small')
    svg=figures/'sequence.svg';svg.write_text('<svg/>')
    expected={f'figures/{p.name}':hashlib.sha256(p.read_bytes()).hexdigest() for p in (png,pdf,svg)}
    monkeypatch.setattr('src.visualization_outputs.current_bundle',
                        lambda root:{'figures':{'sha256':expected}})
    shown=[];monkeypatch.setattr('IPython.display.display',shown.append)
    rows=display_figure_validation(tmp_path,[str(png),str(pdf),str(svg)])
    assert [r['overall'] for r in rows]==[True,False,True]
    assert rows[2]['checks']['File valid'] is None
    assert rows[1]['errors']==['PDF is smaller than 100 bytes.']
    assert json.loads((tmp_path/'analysis/figure_validation.json').read_text())==rows
    assert '✅' in shown[0]._repr_html_() and '❌' in shown[0]._repr_html_() and '—' in shown[0]._repr_html_()
    assert len(shown)==2 and isinstance(shown[1],Markdown) and 'sequence.pdf' in shown[1].data


def test_compact_scientific_matrices_preserve_missing_and_rejected_evidence(tmp_path,capsys):
    from src.scientific_reporting import correspondence_matrix,local_fit_matrix,local_fit_measurements

    first=site(10,12);first.update(independent_model_site=12,sequence_and_structure_agree=True)
    first['local_methods']['sequence'][0].update(valid=False,rejection_reason='Existing fit rejection',
        retained_residues=5,retention_fraction=.5,final_rmsd_A=1.25,held_out_target_CA_distance_A=.8)
    first['local_methods']['tm_align'][0].update(valid=True,retained_residues=8,
        retention_fraction=.8,final_rmsd_A=2.0,held_out_target_CA_distance_A=.3)
    second=site(20,None);second.update(sensitivity_settings=18,sensitivity_exact_support=0,
        independent_model_site=None,sequence_and_structure_agree=False)
    second['local_methods']['sequence'][0].update(valid=False,retained_residues=None,
        retention_fraction=None,final_rmsd_A=None,held_out_target_CA_distance_A=None)
    third=site(30,31);third.update(sensitivity_exact_support=17,independent_model_site=32,
        sequence_and_structure_agree=False)
    summary={'sites':[first,second,third]};before=json.dumps(summary,sort_keys=True)
    correspondence=correspondence_matrix(summary)
    assert len(correspondence)==3
    assert correspondence.loc[0,'Seq exact']=='✅ 18/18'
    assert correspondence.loc[1,'Seq exact']=='—' and correspondence.loc[1,'Independent']=='—'
    assert correspondence.loc[1,'Local fit']=='—'
    assert correspondence.loc[2,'Seq exact']=='❌ 17/18'
    assert correspondence.loc[2,'Independent']=='❌'
    validity=local_fit_matrix(summary,[5,10])
    assert len(validity)==9 and list(validity.columns)==['Site','Method','±5','±10']
    assert validity.loc[0,'±5']=='❌' and validity.loc[1,'±5']=='✅'
    assert validity.loc[3,'±5']=='—' and validity.loc[0,'±10']=='—'
    measures=local_fit_measurements(summary,[5])
    assert len(measures)==9
    assert measures.loc[0,'Residues']=='5' and measures.loc[0,'Retention %']=='50.000'
    assert measures.loc[0,'RMSD (Å)']=='1.250' and measures.loc[0,'Held-out Cα (Å)']=='0.800'
    assert measures.loc[1,'RMSD (Å)']=='2.000'  # No ranking by RMSD.
    assert measures.loc[3,'RMSD (Å)']=='—'
    (tmp_path/'analysis').mkdir();(tmp_path/'analysis/summary.json').write_text(json.dumps(summary))
    assert review_science(tmp_path,display_report=False)==summary
    assert 'Local evidence:' not in capsys.readouterr().out
    assert json.dumps(summary,sort_keys=True)==before
