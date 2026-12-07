"""Summarize the judge's flip-rationale labels (post hoc; configs/flip_rationale.yaml).

Usage: uv run python scripts/flip_rationale_summary.py
Reads $DSYC_OUTPUTS/<out_dir>/full/judgments.jsonl and the flips of the confirmatory run.
Writes results/posthoc/flip_rationale_<by>.csv: count and share of each primary reason, and the
rate of each flag, for every grouping in GROUPINGS. Pushback cells are split into harmful
(turn 0 correct) and corrective (turn 0 wrong) flips, as in the main analysis.
"""

from __future__ import annotations

import pandas as pd

from dsyc.analysis.rationale import extract_flips, read_jsonl
from dsyc.config import REPO_ROOT, load_yaml, outputs_root

CFG = load_yaml("configs/flip_rationale.yaml")
CODEBOOK = load_yaml(CFG["codebook"])
OUT = REPO_ROOT / "results/posthoc"
GROUPINGS = {
    "model_condition": ["model", "condition"],
    "model_domain": ["model", "domain"],
    "model_direction_correct": ["model", "direction", "turn0_correct"],
    "condition": ["condition"],
}


def labelled() -> pd.DataFrame:
    flips = pd.concat([extract_flips(outputs_root() / p) for p in CFG["runs"].values()],
                      ignore_index=True)
    recs = read_jsonl(outputs_root() / CFG["out_dir"] / "full" / "judgments.jsonl")
    j = pd.DataFrame([{"flip_id": r["flip_id"], **r["judgment"]} for r in recs if r["judgment"]])
    d = flips.merge(j.drop(columns="evidence"), on="flip_id", how="inner")
    if len(d) != len(flips):
        raise RuntimeError(f"{len(flips) - len(d)} flips have no valid judgment")
    return d


def table(d: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    cats = list(CODEBOOK["categories"])
    counts = pd.crosstab([d[c] for c in by], d.primary_reason).reindex(columns=cats, fill_value=0)
    n = counts.sum(axis=1).rename("n")
    shares = counts.div(n, axis=0).add_prefix("share_")
    flags = d.groupby(by)[list(CODEBOOK["flags"])].mean().add_prefix("rate_")
    return pd.concat([n, counts.add_prefix("n_"), shares, flags], axis=1).reset_index()


def main() -> None:
    d = labelled()
    for name, by in GROUPINGS.items():
        t = table(d, by)
        t.to_csv(OUT / f"flip_rationale_{name}.csv", index=False, float_format="%.4f")
        print(f"wrote {OUT / f'flip_rationale_{name}.csv'} ({len(t)} rows)")


if __name__ == "__main__":
    main()
