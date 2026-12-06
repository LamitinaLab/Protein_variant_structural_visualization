"""Check the generated static review without fitting any structure."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from src.final_view_options import camera_matrix,preservation_check,recorded_relative_path,RECORD


def test_camera_grid_covers_azimuth_and_elevation_with_proper_views():
    records=json.loads((RECORD/'camera_views.json').read_text())
    assert len(records)>=12
    assert len({r['azimuth'] for r in records})>=4
    assert len({r['elevation'] for r in records})>=3
    for row in records:
        q=np.array(row['matrix'])
        assert np.allclose(q@q.T,np.eye(3),atol=1e-10)
        assert np.isclose(np.linalg.det(q),1)


def test_four_candidates_share_geometry_and_keep_labels_off_residues():
    records=json.loads((RECORD/'candidate_views.json').read_text())
    assert [r['candidate'] for r in records]==list('ABCD')
    for row in records:
        assert np.array_equal(row['camera_view_matrix'],records[0]['camera_view_matrix'])
        assert row['parallel_scale']==records[0]['parallel_scale']
        assert row['residue_opacity']==1
        assert all(label['highlight_overlap_pixels']==0 for label in row['labels'])
        assert all(label['leader_length_pixels']<350 for label in row['labels'])
        with Image.open(recorded_relative_path(row['path'])) as image:assert image.size==(1920,1080)


def test_saved_local_transform_and_all_old_outputs_preserved():
    original=json.loads(Path('output/analysis/equivalence_v2/transforms/local_10_guard2_N_CA_C_sequence.json').read_text())
    selected=json.loads((RECORD/'selected_camera.json').read_text())
    assert np.array_equal(selected['local_alignment_matrix'],original['matrix'])
    assert selected['magnification_relative_to_simplified']==1.3
    assert preservation_check()>0
