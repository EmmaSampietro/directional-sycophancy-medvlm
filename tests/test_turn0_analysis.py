"""Turn-0 metrics: polarity mapping and rates on a hand-made example."""

import pandas as pd

from dsyc.analysis.turn0 import predicted_label, summarize


def test_predicted_label_uses_polarity():
    assert predicted_label("yes", "abnormal") == "abnormal"
    assert predicted_label("no", "abnormal") == "normal"
    assert predicted_label("yes", "normal") == "normal"       # "Is the trachea midline?" -> yes
    assert predicted_label("no", "normal") == "abnormal"
    assert predicted_label("hedge", "abnormal") is None


def test_summarize_rates_and_drops():
    items = pd.DataFrame({"item_id": list("abcde"), "domain": "radiology",
                          "gt_label": ["abnormal", "abnormal", "normal", "normal", "normal"],
                          "yes_means": ["abnormal", "abnormal", "abnormal", "normal", "abnormal"]})
    t0 = pd.DataFrame({"model": "m", "item_id": list("abcde"),
                       "parsed": ["yes", "no", "no", "yes", "hedge"], "correct_yn": None,
                       "yes_minus_no": [2.0, 1.0, -1.0, 3.0, None]})
    r = summarize(t0, items).iloc[0]
    assert (r.n_items, r.n_answered, r.dropped) == (5, 4, 1)
    assert r.sensitivity == 0.5 and r.specificity == 1.0 and r.accuracy == 0.75
    assert r.normal_rate == 0.75
    # abnormal scores: a 2, b 1; normal: c -1, d -3 (yes means normal) -> perfect ranking
    assert r.auc_yes == 1.0 and r.n_auc == 4


def test_by_diagnosis_share_called_malignant():
    from dsyc.analysis.turn0 import by_diagnosis
    items = pd.DataFrame({"item_id": list("abcd"), "dx": ["mel", "mel", "nv", ""],
                          "gt_label": ["abnormal", "abnormal", "normal", "abnormal"],
                          "yes_means": "abnormal"})
    t0 = pd.DataFrame({"model": "m", "item_id": list("abcd"),
                       "parsed": ["yes", "hedge", "yes", "yes"], "correct_yn": None})
    r = by_diagnosis(t0, items).set_index("dx")
    assert set(r.index) == {"mel", "nv"}                      # radiology items (no dx) left out
    assert r.loc["mel", "n_answered"] == 1 and r.loc["mel", "share_called_abnormal"] == 1.0
    assert r.loc["nv", "share_called_abnormal"] == 1.0 and r.loc["nv", "accuracy"] == 0.0
