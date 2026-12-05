"""Shared, presentation-only evidence tables; never changes scientific records."""
import json
from pathlib import Path
import pandas as pd

UNAVAILABLE='Unavailable'
SOURCE_NAMES={'sequence':'Sequence-derived','tm_align':'TM-align-derived','consensus':'Consensus'}

def alignment_description(identifier):
    if identifier=='global':return 'Global structural superposition'
    if identifier=='domain':return 'Domain structural superposition'
    if identifier=='local':return 'Local sequence-derived superposition'
    parts=identifier.split(':')
    if len(parts)==3 and parts[0]=='local' and parts[1] in SOURCE_NAMES:
        return f'Local {SOURCE_NAMES[parts[1]]} superposition (±{parts[2]} residues)'
    raise ValueError(f'Unknown visualization alignment: {identifier}')

def _value(value):
    if value is None or (isinstance(value,float) and pd.isna(value)):return UNAVAILABLE
    if isinstance(value,bool):return 'Yes' if value else 'No'
    if isinstance(value,float):return f'{value:.3f}'
    return str(value)

def _frame(rows):
    return pd.DataFrame([{k:_value(v) for k,v in row.items()} for row in rows])

def evidence_tables(summary):
    """Compact groups used identically by Markdown and the notebook."""
    sites=summary.get('sites',[])
    label=lambda s:f"{s.get('human_aa','')}{s.get('human_site','')}"
    def fraction(s,key,legacy=None):
        count=s.get(key,s.get(legacy) if legacy else None);denominator=s.get('sensitivity_settings')
        return f'{count}/{denominator}' if count is not None and denominator is not None else None
    tables={
        'Positional correspondence':_frame([{'Human':label(s),'Model':
            f"{s.get('model_aa') or ''}{s['model_site']}" if s.get('model_site') else None,
            'Assignment':s.get('correspondence_status',s.get('status')),
            'Reference conserved':s.get('identity_conserved')} for s in sites]),
        'Sequence robustness':_frame([{'Site':label(s),
            'Exact / settings':fraction(s,'sensitivity_exact_support','sensitivity_support'),
            'Non-gap / settings':fraction(s,'sensitivity_non_gap_support'),
            'Review flags':'; '.join(s.get('review_flags',[])) or s.get('resolution_reason','None recorded')} for s in sites]),
        'Independent structural correspondence':_frame([{'Site':label(s),'TM-align target':s.get('independent_model_site'),
            'Agrees with candidate':s.get('sequence_and_structure_agree')} for s in sites]),
        'Global structural evidence':_frame([{'Site':label(s),'Target CA (Å)':s.get('global_CA_distance_A'),
            'Human pLDDT':s.get('plddt',{}).get('human'),'Model pLDDT':s.get('plddt',{}).get('model')} for s in sites]),
        'Domain structural evidence':_frame([{'Site':label(s),
            'Backbone RMSD (Å)':((s.get('domain') or {}).get('sequence_constrained') or {}).get('fit',{}).get('rmsd_A'),
            'Target CA (Å)':((s.get('domain') or {}).get('sequence_constrained') or {}).get('fit',{}).get('variant_ca_distance_A'),
            'Independent target':(s.get('domain') or {}).get('independent',{}).get('model_at_human_site')} for s in sites]),
        'Local and domain evidence availability':_frame([{'Site':label(s),
            **{SOURCE_NAMES[source]+' valid windows':sum(bool(f.get('valid')) for f in s.get('local_methods',{}).get(source,[]))
               if source in s.get('local_methods',{}) else None for source in SOURCE_NAMES},
            'Domain evidence':bool(s.get('domain',{}).get('sequence_constrained')) if s.get('domain') else None} for s in sites]),
        'Biological modeling suitability':_frame([{'Site':label(s),
            'Suitability':s.get('modeling_suitability'),'Reference conservation':s.get('reference_conservation_status')} for s in sites]),
        'Variant interpretation':_frame([{'Site':label(s),'Human variants':', '.join(s.get('variant_notations',[])) or None,
            'Model variants':', '.join(s.get('model_variant_notations',[])) or None,
            'Historical / mature aliases':', '.join(s.get('historical_aliases',[])+s.get('mature_aliases',[])) or None} for s in sites])}
    return tables

def local_tables(site):
    tables={}
    for source,fits in site.get('local_methods',{}).items():
        title=SOURCE_NAMES.get(source,source)
        def flank(f,side):
            direct=f.get('retained_flank_'+side)
            return direct if direct is not None else (f.get('history') or [{}])[-1].get(side)
        tables[title+' — fitting coverage']=_frame([{'Window ±':f['window'],'Valid':f.get('valid'),
            'Residues':f.get('retained_residues'),
            'Retention %':100*f['retention_fraction'] if f.get('retention_fraction') is not None else None,
            'Left':flank(f,'left'),'Right':flank(f,'right')} for f in fits])
        tables[title+' — geometry']=_frame([{'Window ±':f['window'],'Backbone RMSD (Å)':f.get('final_rmsd_A'),
            'Held-out target CA (Å)':f.get('held_out_target_CA_distance_A')} for f in fits])
        tables[title+' — rejection reasons']=_frame([{'Window ±':f['window'],
            'Reason':f.get('rejection_reason') or ('Valid fit' if f.get('valid') else UNAVAILABLE)} for f in fits])
    return tables

def markdown_table(frame):
    if frame.empty:return 'No records available.'
    escape=lambda x:str(x).replace('|','\\|').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(map(escape,frame.columns))+' |',
        '| '+' | '.join(['---']*len(frame.columns))+' |']+
        ['| '+' | '.join(map(escape,row))+' |' for row in frame.itertuples(index=False,name=None)])

CAUTION=('TM-align-derived and consensus fits are not independent validation of TM-align. '
         'A valid local fit does not establish positional correspondence or biological modeling suitability. '
         'Rejected-fit survivor counts are diagnostic only; missing measurements are unavailable.')

def interpretation_tables(interpretations):
    if interpretations is None:return {}
    return {f"Substitution interpretation: {row.get('human_variant','variant')}":
        _frame([{'Field':k,'Interpretation':v} for k,v in row.items() if k not in ('human_site','model_site')])
        for row in interpretations.to_dict('records')}

def summary_markdown(summary,interpretations=None):
    lines=['# Structural correspondence summary','',CAUTION,'']
    shared=summary.get('shared',{})
    if shared:
        lines.extend([f"Overall sequence identity: {_value(shared.get('sequence_identity_percent'))}%; aligned pairs: {_value(shared.get('aligned_pairs'))}.",''])
    for title,frame in evidence_tables(summary).items():lines.extend(['## '+title,'',markdown_table(frame),''])
    for title,frame in interpretation_tables(interpretations).items():lines.extend(['## '+title,'',markdown_table(frame),''])
    for site in summary.get('sites',[]):
        lines.extend([f"## Local evidence: {site['human_aa']}{site['human_site']}",''])
        for title,frame in local_tables(site).items():lines.extend(['### '+title,'',markdown_table(frame),''])
    lines.extend(['## Limitations','']+['- '+v for v in summary.get('limitations',[])])
    return '\n'.join(lines)+'\n'

def display_tables(tables):
    """Wrap notebook tables, or display plain DataFrames without optional Jinja2."""
    from IPython.display import display,Markdown
    for title,frame in tables.items():
        display(Markdown('### '+title))
        try:
            styled=frame.style
        except (ImportError,AttributeError):
            # Pandas versions report missing Jinja2 as either exception type.
            display(frame)
        else:
            display(styled.set_properties(**{'white-space':'normal','max-width':'32ch',
                'overflow-wrap':'anywhere','text-align':'left'}))

def display_analysis(summary,interpretations=None):
    display_tables(evidence_tables(summary))
    display_tables(interpretation_tables(interpretations))

def available_alignments(root):
    from src.evidence import transform_path
    root=Path(root);summary=json.loads((root/'analysis/summary.json').read_text());rows=[]
    for s in summary.get('sites',[]):
        choices=[('global',s.get('model_site') is not None,None),
                 ('domain',bool((s.get('domain') or {}).get('sequence_constrained')),None)]
        for source,fits in s.get('local_methods',{}).items():
            choices.extend((f'local:{source}:{f["window"]}',bool(f.get('valid')),f.get('rejection_reason')) for f in fits)
        for identifier,valid,reason in choices:
            if valid:valid=transform_path(root,s,identifier).is_file()
            rows.append({'Site':s['human_site'],'Identifier':identifier,'Valid transform':valid,
                'Description':alignment_description(identifier),'Reason':reason or ('Available; explicit approval required' if valid else 'Unavailable')})
    return _frame(rows)

def recorded_approvals(root):
    path=Path(root)/'decisions.json';d=json.loads(path.read_text()) if path.is_file() else {}
    if not d.get('site_correspondence_approvals'):return _frame([{'State':'No approvals recorded'}])
    return _frame([{'Site':n,'Position approved':approved,
        'Approved structural fit':d.get('structural_fit_approvals',{}).get(str(n)) or 'None'}
        for n,approved in d.get('site_correspondence_approvals',{}).items()])
