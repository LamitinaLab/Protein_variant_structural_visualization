"""End-to-end YAML multisite workflow against immutable WDR36 input fixtures."""
import shutil
from pathlib import Path

import pytest

from src.multisite_visualization import MultiSiteScene, render_multisite_movie, select_sites, generate_multisite_figures
from src.run_config import save_configuration
from src.workflow import analyze, retrieve_inputs
from src.yaml_config import prepare_yaml_run
from src.yaml_workflow import approve_correspondences, choose_visualization
from src.archive_utils import readiness
from src.presentation_movie import presentation_data


def test_multisite_analysis_render_selection_and_restart(tmp_path):
    yaml_path=tmp_path/'project.yaml'
    yaml_path.write_text(f'''human: {{gene: WDR36, uniprot: Q8NI36}}
worm: {{gene: Y45F10D.7, uniprot: O62477}}
variants: [N299S, N299C, A300V]
numbering: precursor
project: {{output_directory: '{(tmp_path/'run').as_posix()}'}}
''',encoding='utf-8')
    root,config,_=prepare_yaml_run(yaml_path)
    for source in Path('wdr36/structures').iterdir():
        shutil.copy2(source,root/'structures'/source.name)
    rows=retrieve_inputs(root,download_missing=False)
    assert [r['length'] for r in rows]==[895,924]
    summary=analyze(root,download_missing=False)
    assert len(summary['sites'])==2
    assert len(summary['sites'][0]['substitutions'])==2
    assert (root/'analysis/site_comparison.csv').is_file()
    assert (root/'analysis/substitution_interpretation.csv').is_file()
    root2,_,_=prepare_yaml_run(yaml_path)
    assert root2==root and analyze(root,download_missing=False)==summary
    approve_correspondences(root,[299])
    with pytest.raises(PermissionError):choose_visualization(root,[299,300],'sequential','global')
    approve_correspondences(root,[299,300])
    assert choose_visualization(root,[299,300],'auto','auto')['movie_mode']=='sequential'
    single_data=presentation_data(config,root,299,'global')
    assert single_data['variant_lines'][0]==('N299S / N299C',)
    assert single_data['residue_labels']==('Human N299','C. elegans N296')
    assert 'Conserved residue' in single_data['final_annotation']
    config['animation']['preview_resolution']=[320,180];config['animation']['preview_fps']=2
    save_configuration(root/'config.json',config)
    for mode,selected in [('single',[299]),('simultaneous',[299,300]),('sequential',[299,300])]:
        sites,actual,fit=select_sites(config,root,selected,mode,'global')
        scene=MultiSiteScene(config,root,sites,actual,fit,(320,180))
        try:
            assert scene.frame(12).shape==(180,320,3)
            assert scene.frame(22).shape==(180,320,3)
            if mode=='sequential':
                assert scene._state(21.9)['current']==299
                assert scene._state(22.1)['current']==300
                assert scene._state(24.0)['current']==300
                assert (scene._state(24.0)['focus']==scene._state(28.9)['focus']).all()
        finally:scene.close()
    figure_paths=generate_multisite_figures(config,root,[299,300],'sequential','global')
    assert len(figure_paths)==9 and all(path.is_file() for path in figure_paths)
    result=render_multisite_movie(config,root,[299,300],'sequential','global',preview=True)
    assert result['duration']>=28.5 and result['representative_frames_decoded']==3
    single=render_multisite_movie(config,root,[299],'single','global',preview=True)
    simultaneous=render_multisite_movie(config,root,[299,300],'simultaneous','global',preview=True)
    assert single['duration']==22 and simultaneous['duration']==22
    subset_figures=generate_multisite_figures(config,root,[299],'single','global')
    assert all(path.is_file() for path in subset_figures)
    assert analyze(root,download_missing=False)==summary
    assert readiness(root)['ready']
