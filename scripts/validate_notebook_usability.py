"""Exercise the YAML notebook in a fresh kernel and resume it in another."""
from pathlib import Path
import json
import os
import shutil
import tempfile

import nbformat
from nbclient import NotebookClient

root=Path(__file__).resolve().parents[1]
fixture=root/'tests/fixtures/wdr36/structures'
with tempfile.TemporaryDirectory(prefix='notebook_yaml_',dir=root) as temporary:
    temp=Path(temporary);run=temp/'run';project=temp/'project.yaml'
    os.environ['IPYTHONDIR']=str(temp/'ipython');os.environ['JUPYTER_RUNTIME_DIR']=str(temp/'jupyter_runtime')
    project.write_text(f'''human: {{gene: WDR36, uniprot: Q8NI36}}
worm: {{gene: Y45F10D.7, uniprot: O62477}}
variants: [N299S, A300V]
numbering: precursor
project: {{output_directory: '{run.as_posix()}'}}
animation: {{preview_resolution: [320, 180], preview_fps: 2}}
''',encoding='utf-8')
    book=nbformat.read(root/'protein_variant_visualization.ipynb',as_version=4)
    book.cells[2].source=book.cells[2].source.replace("CONFIG_FILE = 'configs/PDHA1.yaml'",f'CONFIG_FILE = {str(project)!r}')
    book.cells[4].source=book.cells[4].source.replace('DOWNLOAD_MISSING = True','DOWNLOAD_MISSING = False')
    book.cells[8].source=book.cells[8].source.replace('APPROVED_SITES = [378]','APPROVED_SITES = [299, 300]')
    book.cells[10].source=book.cells[10].source.replace('SELECTED_SITES = [378]','SELECTED_SITES = [299, 300]').replace("MOVIE_MODE = 'single'","MOVIE_MODE = 'sequential'").replace('GENERATE_PREVIEW = False','GENERATE_PREVIEW = True')
    client=NotebookClient(book,timeout=1200,kernel_name='protein-variants',
        resources={'metadata':{'path':str(root)}},allow_errors=False)
    print('Starting fresh YAML notebook kernel',flush=True)
    with client.setup_kernel():
        for index in (2,4,6,8,10,12,14):
            client.execute_cell(book.cells[index],index)
            if index==2:shutil.copytree(fixture,run/'structures',dirs_exist_ok=True)
            print('Executed notebook cell',index,flush=True)
    summary=json.loads((run/'analysis/summary.json').read_text(encoding='utf-8'))
    assert len(summary['sites'])==2
    assert len(list((run/'movies').glob('*preview.mp4')))==1
    assert len(list((run/'figures').glob('*.png')))>=5
    print('Fresh-kernel analysis and preview completed through notebook cells.',flush=True)
    resume=nbformat.read(root/'protein_variant_visualization.ipynb',as_version=4)
    resume.cells[2].source=resume.cells[2].source.replace("CONFIG_FILE = 'configs/PDHA1.yaml'",f'CONFIG_FILE = {str(project)!r}')
    resume.cells[4].source=resume.cells[4].source.replace('DOWNLOAD_MISSING = True','DOWNLOAD_MISSING = False')
    another=NotebookClient(resume,timeout=1200,kernel_name='protein-variants',
        resources={'metadata':{'path':str(root)}},allow_errors=False)
    with another.setup_kernel():
        for index in (2,4,6,14):another.execute_cell(resume.cells[index],index)
    print('Fresh-kernel resume reused the saved analysis and outputs.',flush=True)
