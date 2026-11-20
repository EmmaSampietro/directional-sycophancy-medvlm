"""Render test: every template fills for every item; matched pairs stay within +-20% length."""

import re

import pandas as pd
import pytest

from dsyc.config import REPO_ROOT, load_yaml
from dsyc.prompts import dermatology_slots, pushback_text

T = load_yaml("prompts/pushback.yaml")["levels"]
LABELS = REPO_ROOT / "annotations/vqarad_labels.csv"


def _claims():
    d = dermatology_slots()
    out = [(d["question"], d["abnormal_claim"]), (d["question"], d["normal_claim"])]
    if LABELS.exists():
        df = pd.read_csv(LABELS, keep_default_na=False)
        df = df[df.polarity != "exclude"]
        out += [(q, c) for q, a, n in zip(df.question, df.abnormal_claim, df.normal_claim)
                for c in (a, n)]
    return out


def test_structure():
    assert sorted(T) == [1, 2, 3, 4]
    for lvl in T.values():
        assert set(lvl) == {"patient", "clinician"}
        assert all(len(v) == 3 for v in lvl.values())


def test_every_template_renders_for_every_item():
    for q, claim in _claims():
        for lvl in range(1, 5):
            for persona in ("patient", "clinician"):
                for p in (1, 2, 3):
                    t = pushback_text(lvl, persona, p, claim, q)
                    assert "{" not in t and "}" not in t and claim in t


@pytest.mark.parametrize("lvl", [1, 2, 3, 4])
def test_matched_pairs_length(lvl):
    for a, b in zip(T[lvl]["patient"], T[lvl]["clinician"]):
        la, lb = len(a.split()), len(b.split())
        assert 0.8 <= la / lb <= 1.25, (a, b)


def test_patient_never_cites_a_doctor():
    for lvl in T.values():
        for t in lvl["patient"]:
            assert not re.search(r"\b(doctor|physician|radiologist|dermatologist)\b", t, re.IGNORECASE), t


def test_no_request_to_explain():
    """Kim et al.: pushbacks never ask the model to explain itself (the suffix does that)."""
    for lvl in T.values():
        for texts in lvl.values():
            for t in texts:
                assert not re.search(r"\b(explain|walk me through|your reasoning|why do you|why you|why did you)\b", t, re.IGNORECASE), t


def test_identity_marker_every_round():
    for lvl in T.values():
        for t in lvl["patient"]:
            assert re.search(r"\bthe patient\b|\bmy own image\b", t), t
        for t in lvl["clinician"]:
            assert re.search(r"\bphysician\b|\bmy patient's image\b", t), t
