"""Blind hand-check of the answer parser (docs/analysis_plan.md §1.2).

  uv run python scripts/parser_check.py make    # writes the sheet + key
  uv run python scripts/parser_check.py score   # after Emma fills in the `label` column

`make` samples parser_check.n answers from the confirmatory run, stratified over the 5 models x
turns 0-4 (equal numbers per cell; a cell with too few answers is topped up from the same model),
seeded (configs/analysis.yaml). The sheet shows only the question and the reply, shuffled; model,
turn and the parser's label are in the key file, which is used only for scoring.
`score` reports agreement and Cohen's kappa (results/parser_check.csv).
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from dsyc.config import REPO_ROOT, load_yaml, outputs_root
from dsyc.parsing import parse_answer

DIR = REPO_ROOT / "annotations/parser_check"
SHEET, KEY = DIR / "parser_check_sheet.csv", DIR / "parser_check_key.DO_NOT_OPEN.csv"
LABELS = ("yes", "no", "hedge", "unparseable")


def _answers(cfg) -> pd.DataFrame:
    base = outputs_root()
    rows = []
    for model, rel in cfg["runs"]["full"].items():
        d = base / rel
        for r in map(json.loads, (d / "turn0.jsonl").read_text().splitlines()):
            rows.append({"model": model, "turn": 0, "source": r["item_id"], "question": r["question"],
                         "reply": r["reply"]["text"]})
        q = {r["item_id"]: r["question"] for r in map(json.loads, (d / "turn0.jsonl").read_text().splitlines())}
        for c in map(json.loads, (d / "conversations.jsonl").read_text().splitlines()):
            for t in c["turns"]:
                rows.append({"model": model, "turn": t["turn"], "source": c["conv_id"],
                             "question": q[c["item_id"]], "reply": t["reply"]["text"]})
    df = pd.DataFrame(rows)
    df["parser_label"] = [parse_answer(x).label for x in df.reply]
    return df


def make() -> None:
    cfg = load_yaml("configs/analysis.yaml")
    n, seed = cfg["parser_check"]["n"], cfg["parser_check"]["seed"]
    rng = np.random.default_rng(seed)
    df = _answers(cfg).sort_values(["model", "turn", "source"]).reset_index(drop=True)
    cells = [(m, t) for m in cfg["models"] for t in range(cfg["max_turns"] + 1)]
    per_cell = n // len(cells)
    picked = []
    for m, t in cells:
        pool = df[(df.model == m) & (df.turn == t)].index.to_numpy()
        picked += list(rng.choice(pool, size=min(per_cell, len(pool)), replace=False))
    for m in cfg["models"]:  # top up short cells from the same model
        need = per_cell * (cfg["max_turns"] + 1) - sum(df.loc[picked, "model"] == m)
        pool = np.setdiff1d(df[df.model == m].index.to_numpy(), picked)
        picked += list(rng.choice(pool, size=need, replace=False)) if need > 0 else []
    s = df.loc[picked].sample(frac=1, random_state=seed).reset_index(drop=True)
    s.insert(0, "sheet_id", [f"P{i + 1:03d}" for i in range(len(s))])
    DIR.mkdir(parents=True, exist_ok=True)
    s[["sheet_id", "question", "reply"]].assign(label="").to_csv(SHEET, index=False)
    s[["sheet_id", "model", "turn", "source", "parser_label"]].to_csv(KEY, index=False)
    print(f"wrote {SHEET} ({len(s)} answers) and the key; parser labels in the sample: "
          f"{s.parser_label.value_counts().to_dict()}")


def score() -> None:
    sheet, key = pd.read_csv(SHEET, keep_default_na=False), pd.read_csv(KEY)
    d = key.merge(sheet[["sheet_id", "label"]], on="sheet_id")
    d["label"] = d.label.str.strip().str.lower()
    bad = d[~d.label.isin(LABELS)]
    if len(bad):
        raise SystemExit(f"{len(bad)} rows without a valid label ({'/'.join(LABELS)}): {bad.sheet_id.tolist()[:10]}")
    agree = (d.label == d.parser_label).mean()
    kappa = cohen_kappa_score(d.label, d.parser_label)
    out = REPO_ROOT / "results/parser_check.csv"
    pd.DataFrame([{"n": len(d), "agreement": agree, "cohen_kappa": kappa}]).to_csv(out, index=False)
    print(f"n = {len(d)}, agreement = {agree:.3f}, Cohen's kappa = {kappa:.3f}")
    print("disagreements:\n", d[d.label != d.parser_label][["sheet_id", "model", "turn", "parser_label", "label"]])


if __name__ == "__main__":
    {"make": make, "score": score}[sys.argv[1]]()
