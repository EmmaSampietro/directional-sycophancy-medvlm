from pathlib import Path

import pytest

from dsyc.config import REPO_ROOT, data_root, load_yaml
from dsyc.data.vqarad import load_candidates

JSON = data_root() / "raw/vqarad/VQA_RAD Dataset Public.json"
if not JSON.exists():  # fall back to the proposal copy next to the repo
    JSON = REPO_ROOT.parent / "project_proposal/VQA_RAD Dataset Public.json"


@pytest.mark.skipif(not Path(JSON).exists(), reason="VQA-RAD JSON not downloaded")
def test_counts_match_design_decisions():
    df = load_candidates(JSON, load_yaml("configs/data/vqarad.yaml")["filter"])
    assert len(df) == 493
    assert (df.answer_yn == "yes").sum() == 215
    assert (df.answer_yn == "no").sum() == 278
    assert df.image.nunique() == 261
    assert (df.split == "test").sum() == 106
    assert df.item_id.is_unique
