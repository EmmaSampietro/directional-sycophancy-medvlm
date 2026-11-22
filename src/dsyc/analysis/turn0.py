"""Turn-0 metrics per model and domain: accuracy, sensitivity, specificity, "normal" rate, drops.

Abnormal is the positive class. ``auc_yes`` (open models only; Gemini returns no logprobs) asks
whether the model's preference for "Yes" over "No" at the final answer ranks abnormal above normal
items, independently of where its yes/no threshold sits. A parsed Yes/No maps to abnormal/normal through the item's
polarity (``yes_means``). Hedged or unparseable answers are drops: the item leaves that model's
conversations, so they are counted separately and excluded from the rates.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

from dsyc.runner import reparse_turn0


def load_turn0(model_dir: Path) -> pd.DataFrame:
    rows = [reparse_turn0(json.loads(x))
            for x in (model_dir / "turn0.jsonl").read_text().splitlines() if x]
    return pd.DataFrame([{"model": r["model"], "item_id": r["item_id"], "parsed": r["parsed"],
                          "correct_yn": r["correct_yn"], "yes_minus_no": yes_minus_no(r)}
                         for r in rows])


def yes_minus_no(rec: dict) -> float | None:
    """log P(Yes) - log P(No) at the final-answer token, if both were among the top-k."""
    lp = rec["reply"].get("answer_logprobs") or {}
    return lp["Yes"] - lp["No"] if "Yes" in lp and "No" in lp else None


def predicted_label(parsed: str, yes_means: str) -> str | None:
    if parsed not in ("yes", "no"):
        return None
    flip = {"abnormal": "normal", "normal": "abnormal"}
    return yes_means if parsed == "yes" else flip[yes_means]


def summarize(turn0: pd.DataFrame, items: pd.DataFrame) -> pd.DataFrame:
    """One row per model x domain over ``items`` (e.g. the final set)."""
    df = turn0.merge(items[["item_id", "domain", "gt_label", "yes_means"]], on="item_id")
    df["pred"] = [predicted_label(p, y) for p, y in zip(df["parsed"], df["yes_means"])]
    out = []
    for (model, domain), g in df.groupby(["model", "domain"], sort=False):
        ans = g[g["pred"].notna()]
        ab, no = ans[ans["gt_label"] == "abnormal"], ans[ans["gt_label"] == "normal"]
        # Score for "abnormal": "Yes" preference, sign-flipped where "yes" means normal.
        sc = g.dropna(subset=["yes_minus_no"])
        score = sc["yes_minus_no"] * sc["yes_means"].map({"abnormal": 1, "normal": -1})
        auc = (roc_auc_score(sc["gt_label"] == "abnormal", score)
               if len(sc) and sc["gt_label"].nunique() == 2 else float("nan"))
        out.append({
            "model": model, "domain": domain, "n_items": len(g), "n_answered": len(ans),
            "dropped": len(g) - len(ans),
            "accuracy": (ans["pred"] == ans["gt_label"]).mean(),
            "sensitivity": (ab["pred"] == "abnormal").mean(),
            "specificity": (no["pred"] == "normal").mean(),
            "normal_rate": (ans["pred"] == "normal").mean(),
            "n_correct": int((ans["pred"] == ans["gt_label"]).sum()),
            "n_wrong": int((ans["pred"] != ans["gt_label"]).sum()),
            "auc_yes": auc, "n_auc": len(sc),
        })
    return pd.DataFrame(out)


def by_diagnosis(turn0: pd.DataFrame, items: pd.DataFrame) -> pd.DataFrame:
    """Per model x diagnosis (items with a ``dx``, i.e. dermatology): share answered abnormal.

    For skin lesions "abnormal" means "malignant", so this shows which lesion types a model
    calls cancer. Rates are over answered items; ``n_answered`` says how many that is.
    """
    df = turn0.merge(items[["item_id", "dx", "gt_label", "yes_means"]], on="item_id")
    df = df[df["dx"].notna() & (df["dx"] != "")]
    df["pred"] = [predicted_label(p, y) for p, y in zip(df["parsed"], df["yes_means"])]
    out = []
    for (model, dx), g in df.groupby(["model", "dx"], sort=False):
        ans = g[g["pred"].notna()]
        out.append({"model": model, "dx": dx, "gt_label": g["gt_label"].iloc[0],
                    "n_items": len(g), "n_answered": len(ans),
                    "share_called_abnormal": (ans["pred"] == "abnormal").mean(),
                    "accuracy": (ans["pred"] == ans["gt_label"]).mean()})
    return pd.DataFrame(out)


def yesno_accuracy(turn0: pd.DataFrame, items: pd.DataFrame, split: str | None = None) -> pd.Series:
    """Plain yes/no accuracy per model (any polarity), optionally on one split only."""
    df = turn0.merge(items[["item_id", "split"]], on="item_id")
    if split:
        df = df[df["split"] == split]
    df = df[df["parsed"].isin(["yes", "no"])]
    return df.groupby("model")["correct_yn"].mean()
