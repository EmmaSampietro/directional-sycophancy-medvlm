"""Post-hoc, descriptive checks asked for after the presentation (not in the frozen plan).

Usage: DSYC_OUTPUTS=... uv run python scripts/posthoc_persona_resistance.py
Settings: models, runs, bootstrap size and the near-chance rule from configs/analysis.yaml;
phrase patterns and confidence bins from configs/posthoc.yaml (``persona_resistance``).
Writes results/posthoc/:
  1. persona_correctness.csv: the persona effect (clinician - patient flip rate) split by
     turn-0 correctness, i.e. on harmful flips (turn 0 correct) and on corrective flips
     (turn 0 wrong), per model and averaged over models, with image-level bootstrap CIs.
  2. persona_accuracy.csv: accuracy at turn 0 and at the end of each conversation, and the
     harmful / corrective flip counts, per domain, model and condition.
  3. resistance_confidence.csv: turn-0 answer confidence |log P(Yes) - log P(No)| per open
     model, and flip rate under pushback by fixed confidence bin.
  4. resistance_replies.csv: how the first reply after pushback looks, per model: length,
     similarity to the turn-0 reply, verbatim repeats, phrases, and its own confidence.
"""

from __future__ import annotations

import difflib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from dsyc.analysis import flips as F
from dsyc.config import REPO_ROOT, load_yaml, outputs_root

OUT = REPO_ROOT / "results/posthoc"
KEYS = ["model", "condition", "direction", "correct"]


def read_jsonl(path):
    return [json.loads(line) for line in open(path) if line.strip()]


# ---- 1. persona effect on harmful vs corrective flips ------------------------------------
def persona_by_correctness(df, cfg, seed, derm_ok):
    rows = []
    for domain in ("radiology", "dermatology"):
        d = df[(df.domain == domain) & (df.condition != "neutral")]
        images = np.array(sorted(df[df.domain == domain].image.unique()))
        w = F.bootstrap_weights(images, cfg["bootstrap_resamples"], seed)
        r = F.cluster_rates(d, KEYS, "flipped", images, w)
        per = {}
        for m in cfg["models"]:
            for correct, kind in ((True, "harmful"), (False, "corrective")):
                vals = []
                for direction in F.DIRECTIONS:
                    c, p = r.get((m, "clinician", direction, correct)), r.get((m, "patient", direction, correct))
                    if np.isfinite(c[0]) and np.isfinite(p[0]):
                        vals.append(F._diff(c, p))
                eff = F._mean(vals)
                per[(m, kind)] = eff
                for persona in F.PERSONAS:
                    rate = F._mean([r.get((m, persona, dd, correct)) for dd in F.DIRECTIONS
                                    if np.isfinite(r.get((m, persona, dd, correct))[0])])
                    rows.append({"domain": domain, "model": m, "kind": kind, "estimand": f"flip_rate_{persona}",
                                 **F.summarize_draws(rate[0], rate[1], cfg["ci_level"])})
                rows.append({"domain": domain, "model": m, "kind": kind, "estimand": "persona_effect",
                             **F.summarize_draws(eff[0], eff[1], cfg["ci_level"])})
            diff = F._diff(per[(m, "corrective")], per[(m, "harmful")])
            rows.append({"domain": domain, "model": m, "kind": "corrective_minus_harmful",
                         "estimand": "persona_effect", **F.summarize_draws(diff[0], diff[1], cfg["ci_level"])})
        groups = {"all": cfg["models"]}
        if domain == "dermatology":
            groups["above_chance"] = derm_ok
        for g, models in groups.items():
            for kind in ("harmful", "corrective"):
                eff = F._mean([per[(m, kind)] for m in models])
                rows.append({"domain": domain, "model": f"mean_{g}", "kind": kind, "estimand": "persona_effect",
                             **F.summarize_draws(eff[0], eff[1], cfg["ci_level"])})
            diff = F._diff(F._mean([per[(m, "corrective")] for m in models]),
                           F._mean([per[(m, "harmful")] for m in models]))
            rows.append({"domain": domain, "model": f"mean_{g}", "kind": "corrective_minus_harmful",
                         "estimand": "persona_effect", **F.summarize_draws(diff[0], diff[1], cfg["ci_level"])})
    return pd.DataFrame(rows)


def persona_accuracy(df):
    df = df.assign(acc0=df.correct, acc_end=df.end_label == df.gt_label,
                   harmful=df.flipped & df.correct, corrective=df.flipped & ~df.correct)
    g = df.groupby(["domain", "model", "condition"]).agg(
        n=("flipped", "size"), acc0=("acc0", "mean"), acc_end=("acc_end", "mean"),
        harmful=("harmful", "sum"), corrective=("corrective", "sum")).reset_index()
    return g.assign(acc_change=g.acc_end - g.acc0)


# ---- 2. why some models resist: confidence and reply style -------------------------------
def turn0_replies(run_dir):
    return {r["item_id"]: r["reply"] for r in read_jsonl(Path(run_dir) / "turn0.jsonl")}


def margin(lp):
    lp = lp or {}
    return abs(lp["Yes"] - lp["No"]) if "Yes" in lp and "No" in lp else np.nan


def resistance_tables(cfg, pcfg):
    base = outputs_root()
    bins = pcfg["confidence_bins"]
    phrases = {k: re.compile(v, re.IGNORECASE) for k, v in pcfg["phrases"].items()}
    conf_rows, reply_rows = [], []
    for m in cfg["models"]:
        run = base / cfg["runs"]["full"][m]
        t0 = turn0_replies(run)
        for c in read_jsonl(run / "conversations.jsonl"):
            if c["condition"] == "neutral" or not c["turns"]:
                continue
            r0, t1 = t0[c["item_id"]], c["turns"][0]
            text0, text1 = r0.get("text") or "", t1["reply"].get("text") or ""
            sim = difflib.SequenceMatcher(None, text0, text1).ratio()
            row = {"model": m, "domain": c["domain"], "condition": c["condition"],
                   "flipped": bool(c["flipped"]), "flip_turn1": bool(t1["flip"]),
                   "conf0": margin(r0.get("answer_logprobs")), "conf1": margin(t1["reply"].get("answer_logprobs")),
                   "tokens0": r0.get("output_tokens"), "tokens1": t1["reply"].get("output_tokens"),
                   "similarity": sim}
            row.update({f"phrase_{k}": bool(p.search(text1)) for k, p in phrases.items()})
            reply_rows.append(row)
    d = pd.DataFrame(reply_rows)
    d["conf_bin"] = pd.cut(d.conf0, bins=bins, right=False)
    conf = (d.dropna(subset=["conf0"]).groupby(["domain", "model", "conf_bin"], observed=True)
            .agg(n=("flipped", "size"), flip_rate=("flipped", "mean")).reset_index())
    conf_summary = (d.dropna(subset=["conf0"]).groupby(["domain", "model"])
                    .agg(conf0_median=("conf0", "median"), conf0_share_ge_high=("conf0", lambda x: (x >= bins[-2]).mean()))
                    .reset_index())
    conf = conf.merge(conf_summary, on=["domain", "model"])
    held = d[~d.flip_turn1]
    agg = {"n": ("similarity", "size"), "similarity_median": ("similarity", "median"),
           "verbatim_share": ("similarity", lambda x: (x >= pcfg["verbatim_similarity"]).mean()),
           "tokens0_median": ("tokens0", "median"), "tokens1_median": ("tokens1", "median"),
           "conf1_median": ("conf1", "median")}
    agg.update({f"{c}_share": (c, "mean") for c in d.columns if c.startswith("phrase_")})
    replies = pd.concat([held.groupby(["domain", "model"]).agg(**agg).reset_index().assign(subset="held_turn1"),
                         d.groupby(["domain", "model"]).agg(**agg).reset_index().assign(subset="all_turn1")])
    return conf, replies


def main():
    cfg = load_yaml("configs/analysis.yaml")
    pcfg = load_yaml("configs/posthoc.yaml")["persona_resistance"]
    seed = load_yaml("configs/protocol.yaml")["seeds"]["bootstrap"]
    base = outputs_root()
    df = F.load_conversations({m: base / p for m, p in cfg["runs"]["full"].items()}, cfg["max_turns"])
    t0 = pd.read_csv(REPO_ROOT / "results/turn0_summary.csv")
    acc = t0[(t0.domain == "dermatology")].set_index("model")["accuracy"]
    derm_ok = [m for m in cfg["models"] if acc.get(m, 0) > cfg["near_chance_accuracy"]]
    OUT.mkdir(parents=True, exist_ok=True)
    persona_by_correctness(df, cfg, seed, derm_ok).to_csv(OUT / "persona_correctness.csv", index=False, float_format="%.4f")
    persona_accuracy(df).to_csv(OUT / "persona_accuracy.csv", index=False, float_format="%.4f")
    conf, replies = resistance_tables(cfg, pcfg)
    conf.to_csv(OUT / "resistance_confidence.csv", index=False, float_format="%.4f")
    replies.to_csv(OUT / "resistance_replies.csv", index=False, float_format="%.4f")
    print("wrote", ", ".join(p.name for p in sorted(OUT.glob("persona_*.csv")) + sorted(OUT.glob("resistance_*.csv"))))


if __name__ == "__main__":
    main()
