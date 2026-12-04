"""New-protein regression checks independent of active_run and archive."""
from pathlib import Path
import pytest
from src.run_config import load_configuration
from src.pipeline import load_inputs,local_window_record
from src.sidechain_environment import environment


def test_orf_name_metadata_and_asparagine_environment_on_second_protein():
    root=Path('wdr36');config=load_configuration(root/'config.json')
    human,worm=load_inputs(config,root)
    assert len(human['sequence'])==895 and len(worm['sequence'])==924
    assert human['sequence'][298]==worm['sequence'][295]=='N'
    h=environment(human,299);w=environment(worm,296)
    assert h['relative_sasa']<.02 and w['relative_sasa']<.02
    assert len(h['contacts_4_A'])==len(w['contacts_4_A'])==8
    assert len(h['hydrogen_bond_candidates'])==len(w['hydrogen_bond_candidates'])==4
    assert all(x['partner_group']=='backbone' for x in h['hydrogen_bond_candidates']+w['hydrogen_bond_candidates'])


def test_local_window_record_has_one_window_field():
    fit={'fit':{'window':5,'fitted_atoms':18,'rmsd_A':.2}}
    assert local_window_record(10,fit)=={'window':10,'fitted_atoms':18,'rmsd_A':.2}
