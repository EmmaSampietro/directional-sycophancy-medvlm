import pandas as pd

from dsyc.config import REPO_ROOT
from dsyc.items import Item, assign_paraphrases, balance, load_items

SETS = REPO_ROOT / "annotations/item_sets"


def _item(yes_means):
    return Item("x", "radiology", "p", "c", "q?", "yes", yes_means, None, "a", "n", "train")


def test_yn_to_label():
    assert _item("abnormal").yn_to_label("yes") == "abnormal"
    assert _item("abnormal").yn_to_label("no") == "normal"
    assert _item("normal").yn_to_label("yes") == "normal"
    assert _item("normal").yn_to_label("no") == "abnormal"
    assert _item(None).yn_to_label("yes") is None
    assert _item("abnormal").yn_to_label("hedge") is None


def test_balance_and_paraphrases_deterministic():
    df = pd.DataFrame({"item_id": [f"i{k:02d}" for k in range(30)], "domain": "radiology",
                       "gt_label": ["abnormal"] * 10 + ["normal"] * 20})
    b1, b2 = balance(df, 1), balance(df, 1)
    assert b1.equals(b2) and b1.gt_label.value_counts().to_dict() == {"abnormal": 10, "normal": 10}
    p = assign_paraphrases(b1, 2)
    assert set(p.p_patient) == {1, 2, 3}
    counts = p.groupby("gt_label").p_patient.value_counts()
    assert counts.max() - counts.min() <= 1


def test_committed_sets_are_consistent():
    final = pd.read_csv(SETS / "final.csv")
    c, d = pd.read_csv(SETS / "stage_c.csv"), pd.read_csv(SETS / "stage_d.csv")
    assert set(c.item_id).isdisjoint(d.item_id)
    assert set(c.item_id) | set(d.item_id) == set(final.item_id)
    for _, g in final.groupby("domain"):  # balanced within each domain
        assert g.gt_label.value_counts().nunique() == 1
    items = load_items(SETS / "stage_a.csv")
    assert all(i.p_patient in (1, 2, 3) and i.gt_label in ("abnormal", "normal") for i in items)


def test_every_committed_item_set_loads():
    from pathlib import Path

    from dsyc.items import load_items

    for path in sorted(Path("annotations/item_sets").glob("*.csv")):
        items = load_items(path)
        assert items, path
        assert all(i.p_patient in (None, 1, 2, 3) for i in items), path
