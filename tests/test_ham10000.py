from pathlib import Path

import pandas as pd
import pytest

from dsyc.config import REPO_ROOT, load_yaml
from dsyc.data.ham10000 import allocate, select

META = REPO_ROOT.parent / "project_proposal/HAM10000_metadata.csv"


def test_allocate_proportional_sums():
    a = allocate({"mel": 614, "bcc": 327}, 150, "proportional")
    assert a == {"mel": 98, "bcc": 52}


def test_allocate_equal_capped():
    a = allocate({"nv": 1367, "bkl": 487, "vasc": 33, "df": 29}, 150, "equal_capped")
    assert a == {"vasc": 33, "df": 29, "bkl": 44, "nv": 44}


@pytest.mark.skipif(not META.exists(), reason="metadata not present")
@pytest.mark.parametrize("strategy", ["proportional", "equal_capped"])
def test_select_is_deterministic_and_one_per_lesion(strategy):
    cfg = load_yaml("configs/data/ham10000.yaml")["selection"]
    meta = pd.read_csv(META)
    a = select(meta, cfg, seed=1, benign_strategy=strategy)
    b = select(meta, cfg, seed=1, benign_strategy=strategy)
    assert a.equals(b)
    assert len(a) == 300 and a.lesion_id.is_unique
    assert (a.label == "malignant").sum() == 150
    assert set(a.dx_type) == {"histo"}
