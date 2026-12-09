import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from amlf import config as C          # noqa: E402
from amlf.framework import Framework  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures"


@pytest.fixture(scope="session")
def fw():
    if not C.MODEL_PATH.exists():
        pytest.exit("Trained artifacts missing - run `python scripts/train.py` first.", returncode=2)
    return Framework.load()


@pytest.fixture(scope="session")
def results():
    return json.loads(C.RESULTS_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def attack_set(fw):
    return fw.attack_set()[0]


@pytest.fixture
def benign_exe():
    return (FIXTURES / "benign_cli64.exe").read_bytes()
