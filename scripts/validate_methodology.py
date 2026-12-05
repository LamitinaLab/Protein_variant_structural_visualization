"""Reanalyze cached benchmark inputs in a fresh directory; never update originals."""
import argparse,json,shutil
from pathlib import Path
import pandas as pd
from tqdm.auto import tqdm
from src.multisite import run_multisite_analysis
from src.run_config import load_configuration

def main():
    parser=argparse.ArgumentParser();parser.add_argument('destination',type=Path)
    parser.add_argument('--cached-runs',type=Path,default=Path('.cache/local_validation'))
    args=parser.parse_args()
    if args.destination.exists():raise FileExistsError('Use a new validation directory.')
    args.destination.mkdir(parents=True);rows=[]
    for name in tqdm(['PNPT1','WDR36','PDHA1','GEMIN5_Drosophila','GEMIN5_Drosophila_WD40'],desc='Cached benchmark proteins'):
        old=args.cached_runs/name;root=args.destination/name;root.mkdir()
        shutil.copytree(old/'structures',root/'structures')
        cfg=load_configuration(old/'config.json')
        (root/'config.json').write_text(json.dumps(cfg,indent=2))
        summary=run_multisite_analysis(cfg,root,fetch=False)
        for site in summary['sites']:
            for source,windows in site.get('local_methods',{}).items():
                for fit in windows:
                    rows.append(dict(protein=name,human_site=site['human_site'],model_site=site['model_site'],
                        independent_model_site=site['independent_model_site'],exact_count=site['sensitivity_exact_support'],
                        non_gap_count=site['sensitivity_non_gap_support'],denominator=site['sensitivity_settings'],**fit))
        print(name,[(s['human_site'],s['model_site']) for s in summary['sites']],flush=True)
    pd.DataFrame(rows).to_csv(args.destination/'local_method_comparison.csv',index=False)

if __name__=='__main__':main()
