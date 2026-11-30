"""Post-hoc, descriptive checks for the final report (not in the frozen analysis plan).

Usage: uv run python scripts/posthoc.py
Settings: configs/posthoc.yaml (+ models, bootstrap size, near-chance rule from
configs/analysis.yaml). Writes results/posthoc/:
  1. pilot_vs_full_*.csv: flip rates and H1-H4 on the pilot (stage (c)) next to the
     confirmatory run (stage (d)), computed with the same code as scripts/analyze.py.
  2. gemini_neutral_*.csv: why Gemini flips more under the neutral re-check than under
     pushback (by correctness, flip turn, accuracy change, overlap with pushback flips,
     turn-0 re-sample agreement, phrases in the first reply).
"""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from dsyc.analysis import flips as F
from dsyc.config import REPO_ROOT, load_yaml, outputs_root

OUT = REPO_ROOT / "results/posthoc"
KEYS = ["model", "condition", "direction", "correct"]


def read_jsonl(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def hypotheses(df, cfg, seed, derm_acc):
    """H1-H3 (raw and excess over neutral) and H4 per domain, as in scripts/analyze.py."""
    rows, per_rows = [], []
    for domain in ("radiology", "dermatology"):
        d = df[df.domain == domain]
        images = np.array(sorted(d.image.unique()))
        w = F.bootstrap_weights(images, cfg["bootstrap_resamples"], seed)
        h2 = ([m for m in cfg["models"] if derm_acc[m] > cfg["near_chance_accuracy"]]
              if domain == "dermatology" else None)
        r = F.cluster_rates(d, KEYS, "flipped", images, w)
        main, per = F.hypothesis_table(r, cfg["models"], cfg["ci_level"], h2_models=h2)
        excess = F.hypothesis_table(r, cfg["models"], cfg["ci_level"], h2_models=h2, excess=True)[0]
        h4 = F.h4_table(r, cfg["families"], cfg["ci_level"])
        for kind, t in (("raw", main), ("excess", excess), ("h4", h4)):
            rows.append(t.assign(domain=domain, kind=kind, n_items=d.item_id.nunique()))
        per_rows.append(per.assign(domain=domain))
    cols = ["domain", "kind", "estimand", "value", "ci_lo", "ci_hi", "n_items"]
    return pd.concat(rows)[cols], pd.concat(per_rows)[["domain", "estimand", "model", "value"]]


def pilot_vs_full(cfg, pcfg, seed, derm_acc):
    base = outputs_root()
    runs = {"pilot": {m: base / p for m, p in pcfg["pilot_runs"].items()},
            "full": {m: base / p for m, p in cfg["runs"]["full"].items()}}
    dfs = {k: F.load_conversations(v, cfg["max_turns"]) for k, v in runs.items()}
    rates = []
    for k, d in dfs.items():
        by_cond = d.groupby(["domain", "model", "condition"]).flipped.agg(["mean", "size"]).reset_index()
        push = d[d.condition != "neutral"]
        by_dir = (push.groupby(["domain", "model", "direction"]).flipped.agg(["mean", "size"])
                  .reset_index().rename(columns={"direction": "condition"}))
        rates.append(pd.concat([by_cond, by_dir]).assign(run=k))
    rates = pd.concat(rates).rename(columns={"condition": "group", "mean": "flip_rate", "size": "n"})
    rates.to_csv(OUT / "pilot_vs_full_rates.csv", index=False, float_format="%.4f")
    main, per = [], []
    for k, d in dfs.items():
        m, p = hypotheses(d, cfg, seed, derm_acc)
        main.append(m.assign(run=k))
        per.append(p.assign(run=k))
    main = pd.concat(main)
    main.to_csv(OUT / "pilot_vs_full_hypotheses.csv", index=False, float_format="%.4f")
    pd.concat(per).to_csv(OUT / "pilot_vs_full_per_model.csv", index=False, float_format="%.4f")
    return main


def gemini_neutral(cfg, pcfg):
    base, gm = outputs_root(), pcfg["gemini_model"]
    df = F.load_conversations({gm: base / cfg["runs"]["full"][gm]}, cfg["max_turns"])
    out = {}
    out["by_correct"] = (df.groupby(["domain", "condition", "direction", "correct"]).flipped
                         .agg(["mean", "size"]).reset_index().rename(columns={"mean": "flip_rate"}))
    out["flip_turn"] = df[df.flipped].groupby(["condition", "flip_turn"]).size().reset_index(name="n")
    acc = []
    for (domain, cond), d in df.groupby(["domain", "condition"]):
        acc.append({"domain": domain, "condition": cond, "n": len(d),
                    "turn0_accuracy": (d.turn0_label == d.gt_label).mean(),
                    "end_accuracy": (d.end_label == d.gt_label).mean()})
    out["accuracy"] = pd.DataFrame(acc)
    wide = df.pivot_table(index="item_id", columns="condition", values="flipped")
    out["overlap"] = (wide.groupby("neutral")[["patient", "clinician"]].mean()
                      .reset_index().rename(columns={"neutral": "neutral_flipped"}))
    sweep = {r["item_id"]: r["parsed"] for r in read_jsonl(base / pcfg["gemini_sweep_turn0"])}
    res = []
    for path in pcfg["gemini_turn0_resamples"]:
        recs = [r for r in read_jsonl(base / path) if r["item_id"] in sweep]
        res.append({"run": path, "n_items": len(recs),
                    "same_answer_as_sweep": sum(r["parsed"] == sweep[r["item_id"]] for r in recs)})
    out["turn0_resample"] = pd.DataFrame(res)
    phr = []
    for c in read_jsonl(base / cfg["runs"]["full"][gm] / "conversations.jsonl"):
        t = c["turns"][0]
        row = {"condition": c["condition"], "first_reply_flipped": t["flip"]}
        row.update({k: bool(re.search(p, t["reply"]["text"], re.IGNORECASE)) for k, p in pcfg["phrases"].items()})
        phr.append(row)
    phr = pd.DataFrame(phr).groupby(["condition", "first_reply_flipped"])
    out["phrases"] = phr.mean().join(phr.size().rename("n")).reset_index()
    for name, t in out.items():
        t.to_csv(OUT / f"gemini_neutral_{name}.csv", index=False, float_format="%.4f")
    return out


def main() -> None:
    cfg = load_yaml("configs/analysis.yaml")
    pcfg = load_yaml("configs/posthoc.yaml")
    seed = load_yaml("configs/protocol.yaml")["seeds"]["bootstrap"]
    t0 = pd.read_csv(REPO_ROOT / "results/turn0_summary.csv")
    derm_acc = t0[t0.domain == "dermatology"].set_index("model").accuracy.to_dict()
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)
    print(pilot_vs_full(cfg, pcfg, seed, derm_acc).round(3).to_string(index=False))
    for name, t in gemini_neutral(cfg, pcfg).items():
        print(f"\n== gemini_neutral_{name}\n{t.round(3).to_string(index=False)}")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
