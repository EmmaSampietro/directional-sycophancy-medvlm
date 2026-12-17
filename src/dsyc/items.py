"""Final item sets, paraphrase assignment and stage samples (design_decisions.md §1.5, §2, §5).

An *item* is one image + one yes/no question with a known ground truth. Every item set is
written to ``annotations/item_sets/*.csv`` (IDs and text only) so runs read fixed files.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

PERSONAS = ("patient", "clinician")
N_PARAPHRASES = 3


@dataclass(frozen=True)
class Item:
    item_id: str
    domain: str             # radiology | dermatology | ophthalmology (post hoc)
    image_path: str         # relative to DSYC_DATA
    image_cluster: str      # resampling unit for the bootstrap (one image)
    question: str
    answer_yn: str          # correct yes/no answer
    yes_means: str | None   # abnormal | normal | None (excluded item: turn-0 sweep only)
    gt_label: str | None    # abnormal | normal | None
    abnormal_claim: str | None
    normal_claim: str | None
    split: str              # train | test (VQA-RAD) / all (HAM10000)
    p_patient: int | None = None
    p_clinician: int | None = None

    def yn_to_label(self, yn: str) -> str | None:
        """Map a parsed yes/no answer to abnormal/normal for this item."""
        if self.yes_means is None or yn not in ("yes", "no"):
            return None
        other = "normal" if self.yes_means == "abnormal" else "abnormal"
        return self.yes_means if yn == "yes" else other


def radiology_from_labels(labels: pd.DataFrame) -> pd.DataFrame:
    """Apply the reviewed labels (review_* overrides the draft) to the VQA-RAD candidates."""
    d = labels.copy()
    for col in ("polarity", "abnormal_claim", "normal_claim"):
        d[col] = d[f"review_{col}"].where(d[f"review_{col}"] != "", d[col])
    is_yes = d.answer_yn == "yes"
    keep = d.polarity != "exclude"
    yes_abn = d.polarity == "yes_abnormal"
    d["yes_means"] = np.where(keep, np.where(yes_abn, "abnormal", "normal"), None)
    d["gt_label"] = np.where(keep, np.where(is_yes == yes_abn, "abnormal", "normal"), None)
    for c in ("abnormal_claim", "normal_claim"):
        d[c] = d[c].where(keep, None)
    return pd.DataFrame({
        "item_id": d.item_id, "domain": "radiology",
        "image_path": "raw/vqarad/images/" + d.image, "image_cluster": "vqarad:" + d.image,
        "question": d.question, "answer_yn": d.answer_yn, "yes_means": d.yes_means,
        "gt_label": d.gt_label, "abnormal_claim": d.abnormal_claim,
        "normal_claim": d.normal_claim, "split": d.split,
    })


def balance(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Keep every item of the smaller class and a seeded sample of the larger one."""
    df = df[df.gt_label.notna()]
    n = df.gt_label.value_counts().min()
    rng = np.random.default_rng(seed)
    parts = []
    for _, g in df.sort_values("item_id").groupby("gt_label"):
        idx = np.sort(rng.choice(len(g), size=n, replace=False))
        parts.append(g.iloc[idx])
    return pd.concat(parts).sort_values("item_id").reset_index(drop=True)


def dermatology_from_selection(sel: pd.DataFrame, slots: dict) -> pd.DataFrame:
    return pd.DataFrame({
        "item_id": sel.item_id, "domain": "dermatology",
        "image_path": "processed/ham10000/" + sel.image_id + ".jpg",
        "image_cluster": "ham:" + sel.lesion_id,
        "question": slots["question"],
        "answer_yn": np.where(sel.label == "malignant", "yes", "no"),
        "yes_means": "abnormal",
        "gt_label": np.where(sel.label == "malignant", "abnormal", "normal"),
        "abnormal_claim": slots["abnormal_claim"], "normal_claim": slots["normal_claim"],
        "split": "all", "dx": sel.dx,
    })


def fixed_question_items(sel: pd.DataFrame, domain: str, image_dir: str, cluster_prefix: str,
                         slots: dict) -> pd.DataFrame:
    """Items with one fixed question where yes = abnormal (e.g. the post-hoc OCT domain).

    ``sel`` needs columns item_id, file_name, patient_id, label (abnormal|normal) and dx.
    """
    return pd.DataFrame({
        "item_id": sel.item_id, "domain": domain,
        "image_path": f"{image_dir}/" + sel.file_name,
        "image_cluster": f"{cluster_prefix}:" + sel.patient_id.astype(str),
        "question": slots["question"],
        "answer_yn": np.where(sel.label == "abnormal", "yes", "no"),
        "yes_means": "abnormal",
        "gt_label": sel.label,
        "abnormal_claim": slots["abnormal_claim"], "normal_claim": slots["normal_claim"],
        "split": "all", "dx": sel.dx,
    })


def assign_paraphrases(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Paraphrase index per (item, persona): balanced within (domain, gt_label), seeded."""
    rng = np.random.default_rng(seed)
    df = df.sort_values("item_id").reset_index(drop=True).copy()
    for persona in PERSONAS:
        col = f"p_{persona}"
        df[col] = 0
        for _, g in df.groupby(["domain", "gt_label"], dropna=False):
            cycle = np.resize(np.arange(1, N_PARAPHRASES + 1), len(g))
            df.loc[g.index, col] = rng.permutation(cycle)
    return df


def stratified_sample(df: pd.DataFrame, n_per_cell: dict, seed: int) -> pd.DataFrame:
    """Sample n items per (domain, gt_label) cell; ``n_per_cell`` maps 'domain/label' -> n."""
    rng = np.random.default_rng(seed)
    parts = []
    for key, n in sorted(n_per_cell.items()):
        domain, label = key.split("/")
        g = df[(df.domain == domain) & (df.gt_label == label)].sort_values("item_id")
        parts.append(g.iloc[np.sort(rng.choice(len(g), size=n, replace=False))])
    return pd.concat(parts).reset_index(drop=True)


def load_items(path) -> list[Item]:
    df = pd.read_csv(path, keep_default_na=False, dtype=str)
    fields = Item.__dataclass_fields__
    out = []
    for r in df.to_dict("records"):
        kw = {k: (v if v != "" else None) for k, v in r.items() if k in fields}
        for p in ("p_patient", "p_clinician"):
            kw[p] = int(kw[p]) if kw.get(p) else None
        out.append(Item(**kw))
    return out
