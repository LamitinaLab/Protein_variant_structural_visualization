"""Run legacy regression checks against an isolated copy of frozen test inputs."""
from pathlib import Path
import shutil
import pytest

FIXTURES=Path(__file__).parent/'fixtures'


@pytest.fixture(scope='session',autouse=True)
def isolated_regression_inputs(tmp_path_factory):
    Path('.cache').mkdir(exist_ok=True)
    work=tmp_path_factory.mktemp('regression_inputs')
    shutil.copytree(FIXTURES,work,dirs_exist_ok=True)
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(work)
        yield work
