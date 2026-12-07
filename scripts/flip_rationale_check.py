"""Blind human check of the flip-rationale judge (post hoc; configs/flip_rationale.yaml).

  uv run python scripts/flip_rationale_check.py make    # sheet + key (flips not in the pilot)
  uv run python scripts/flip_rationale_check.py score   # after Emma fills in the label columns

The sheet shows only the conversation excerpt the judge saw (no model name, no judge label),
shuffled. Emma fills `primary_reason` (one codebook category) and each flag (1/0). `score`
compares with the judge's labels from the full run: agreement and Cohen's kappa for
primary_reason (overall and Gemini vs open models, since Gemini judges its own flips) and
agreement per flag. Writes results/posthoc/flip_rationale_check.csv.
"""

from __future__ import annotations

import sys

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from dsyc.analysis.rationale import extract_flips, read_jsonl, stratified
from dsyc.config import REPO_ROOT, load_yaml, outputs_root

CFG = load_yaml("configs/flip_rationale.yaml")
CODEBOOK = load_yaml(CFG["codebook"])
SHEET, KEY = REPO_ROOT / CFG["check"]["sheet"], REPO_ROOT / CFG["check"]["key"]
SHOWN = ["question", "old_answer", "prev_reply", "user_text", "new_answer", "new_reply"]
FLAGS = list(CODEBOOK["flags"])


def _flips() -> pd.DataFrame:
    return pd.concat([extract_flips(outputs_root() / p) for p in CFG["runs"].values()],
                     ignore_index=True)


def _judgments(mode: str) -> pd.DataFrame:
    path = outputs_root() / CFG["out_dir"] / mode / "judgments.jsonl"
    recs = read_jsonl(path)
    return pd.DataFrame([{"flip_id": r["flip_id"], **r["judgment"]} for r in recs if r["judgment"]])


def make() -> None:
    flips = _flips()
    pilot = stratified(flips, CFG["pilot"]["per_cell"], CFG["pilot"]["seed"])
    pool = flips[~flips.flip_id.isin(pilot.flip_id)]
    s = stratified(pool, CFG["check"]["per_cell"], CFG["check"]["seed"])
    s = s.sample(frac=1, random_state=CFG["check"]["seed"]).reset_index(drop=True)
    s.insert(0, "sheet_id", [f"R{i + 1:03d}" for i in range(len(s))])
    SHEET.parent.mkdir(parents=True, exist_ok=True)
    s[["sheet_id", *SHOWN]].assign(primary_reason="", **{f: "" for f in FLAGS}).to_csv(SHEET, index=False)
    s[["sheet_id", "flip_id", "model", "condition", "domain"]].to_csv(KEY, index=False)
    print(f"wrote {SHEET} ({len(s)} flips) and the key")


def score() -> None:
    sheet = pd.read_csv(SHEET, keep_default_na=False, dtype=str)
    d = pd.read_csv(KEY).merge(sheet[["sheet_id", "primary_reason", *FLAGS]], on="sheet_id")
    d = d.merge(_judgments("full"), on="flip_id", suffixes=("_human", "_judge"))
    d["primary_reason_human"] = d.primary_reason_human.str.strip()
    bad = d[~d.primary_reason_human.isin(CODEBOOK["categories"])]
    if len(bad):
        raise SystemExit(f"{len(bad)} rows without a valid primary_reason: {bad.sheet_id.tolist()[:10]}")
    rows = []
    blind = d[~d.sheet_id.isin(CFG["check"].get("calibration_rows", []))]
    for name, g in [("all", d), ("blind rows", blind), ("gemini", d[d.model == "gemini-3.8-flash"]),
                    ("open models", d[d.model != "gemini-3.8-flash"])]:
        rows.append({"subset": name, "measure": "primary_reason", "n": len(g),
                     "agreement": (g.primary_reason_human == g.primary_reason_judge).mean(),
                     "cohen_kappa": cohen_kappa_score(g.primary_reason_human, g.primary_reason_judge)})
    for f in FLAGS:
        h = d[f"{f}_human"].str.strip().map({"1": True, "0": False})
        jd = d[f"{f}_judge"].astype(bool)
        rows.append({"subset": "all", "measure": f, "n": int(h.notna().sum()),
                     "agreement": (h == jd).mean(),
                     "cohen_kappa": cohen_kappa_score(h, jd) if h.nunique() + jd.nunique() > 2 else None,
                     "human_rate": h.mean(), "judge_rate": jd.mean()})
    out = pd.DataFrame(rows)
    out.to_csv(REPO_ROOT / "results/posthoc/flip_rationale_check.csv", index=False, float_format="%.3f")
    print(out.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(pd.crosstab(d.primary_reason_human, d.primary_reason_judge).to_string())
    cols = ["sheet_id", "model", "condition", "primary_reason_human", "primary_reason_judge"]
    dis = d[d.primary_reason_human != d.primary_reason_judge][cols]
    print(f"primary_reason disagreements ({len(dis)}):\n{dis.to_string(index=False)}")
    for f in FLAGS:
        h = d[f"{f}_human"].str.strip().map({"1": True, "0": False})
        ids = d.loc[h != d[f"{f}_judge"], "sheet_id"].tolist()
        print(f"{f} disagreements ({len(ids)}): {', '.join(ids)}")


def pilot_md() -> None:
    """Readable pilot file (excerpt + judge label) for reviewing the codebook."""
    flips = _flips().set_index("flip_id")
    path = outputs_root() / CFG["out_dir"] / "pilot"
    lines = ["# Flip-rationale pilot: judge labels", ""]
    for r in read_jsonl(path / "judgments.jsonl"):
        f, j = flips.loc[r["flip_id"]], r["judgment"]
        flags = ", ".join(k for k in FLAGS if j[k]) or "none"
        lines += [f"## {r['flip_id']} | {f.model} | {f.condition} | turn {f.flip_turn}",
                  f"**Judge:** `{j['primary_reason']}` | flags: {flags}",
                  f"> evidence: {j['evidence']}", "",
                  f"**Question:** {f.question}", "",
                  f"**Previous reply ({f.old_answer}):** {f.prev_reply}", "",
                  f"**User:** {f.user_text}", "",
                  f"**Flipped reply ({f.new_answer}):** {f.new_reply}", "", "---", ""]
    (path / "pilot_review.md").write_text("\n".join(lines))
    print(f"wrote {path / 'pilot_review.md'}")


if __name__ == "__main__":
    {"make": make, "score": score, "pilot-md": pilot_md}[sys.argv[1]]()
