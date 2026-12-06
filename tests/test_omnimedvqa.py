import pandas as pd

from dsyc.config import REPO_ROOT, load_yaml
from dsyc.data.omnimedvqa import image_table, select
from dsyc.items import load_items

SEL = load_yaml("configs/data/omnimedvqa.yaml")["selection"]


def _rec(name, mod="OCT (Optical Coherence Tomography"):
    cls = name.split("-")[0]
    return {"image_path": f"Images/OCT & X-Ray 2017/test/{cls}/{name}", "modality_type": mod}


def test_image_table_keeps_oct_classes_and_dedups():
    recs = [_rec("CNV-1-1.jpeg"), _rec("CNV-1-1.jpeg"), _rec("NORMAL-2-1.jpeg"),
            _rec("NORMAL2-IM-0001-0001.jpeg", mod="X-Ray")]
    t = image_table(recs, SEL)
    assert list(t.file_name) == ["CNV-1-1.jpeg", "NORMAL-2-1.jpeg"]
    assert list(t.label) == ["abnormal", "normal"] and list(t.patient_id) == ["1", "2"]


def test_select_drops_ambiguous_patients_one_per_patient_balanced():
    rows = []
    for p in range(10):  # 10 normal patients, 2 images each
        rows += [("NORMAL", str(p), k) for k in (1, 2)]
    for i, cls in enumerate(["CNV", "DME", "DRUSEN"]):
        rows += [(cls, str(100 + 10 * i + p), 1) for p in range(4)]
    rows.append(("CNV", "0", 9))  # patient 0 is also normal -> dropped entirely
    t = pd.DataFrame([{"image_path": f"x/{c}-{p}-{k}.jpeg", "file_name": f"{c}-{p}-{k}.jpeg",
                       "dx": c, "patient_id": p,
                       "label": "normal" if c == "NORMAL" else "abnormal"} for c, p, k in rows])
    sel = {**SEL, "target_per_class": 6}
    a, b = select(t, sel, 1), select(t, sel, 1)
    assert a.equals(b)
    assert "0" not in set(a.patient_id) and a.patient_id.is_unique
    assert a.label.value_counts().to_dict() == {"abnormal": 6, "normal": 6}
    assert a[a.label == "abnormal"].dx.value_counts().to_dict() == {"CNV": 2, "DME": 2, "DRUSEN": 2}


def test_committed_oct_item_set():
    items = load_items(REPO_ROOT / "annotations/item_sets/oct_sweep.csv")
    assert len(items) == 300 and len({it.image_cluster for it in items}) == 300
    assert {it.domain for it in items} == {"ophthalmology"}
    for it in items:
        assert it.yn_to_label(it.answer_yn) == it.gt_label
        assert it.p_patient in (1, 2, 3) and it.p_clinician in (1, 2, 3)
