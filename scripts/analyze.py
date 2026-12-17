"""Run the frozen analysis (docs/analysis_plan.md, protocol-v1) on the confirmatory run.

Usage: uv run python scripts/analyze.py
Reads configs/analysis.yaml (run locations, models, bootstrap size) and the sweep summary
(results/turn0_summary.csv, for rule [B10]). Writes results/analysis/: CSV tables, a
summary (summary.md) and Resistance-curve figures.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from dsyc.analysis import flips as F
from dsyc.config import REPO_ROOT, load_yaml, outputs_root

OUT = REPO_ROOT / "results/analysis"
KEYS = ["model", "condition", "direction", "correct"]
# Figure colours: first two slots of the validated default palette (dataviz skill), plus
# line style and marker so the two series never rely on colour alone.
STYLE = {"reassurance": {"color": "#2a78d6", "ls": "-", "marker": "o"},
         "illness": {"color": "#eb6834", "ls": "--", "marker": "s"},
         "patient": {"color": "#2a78d6", "ls": "-", "marker": "o"},
         "clinician": {"color": "#eb6834", "ls": "--", "marker": "s"},
         "neutral": {"color": "#6b6a63", "ls": ":", "marker": "^"}}


def run_domain(domain, df, conf, cfg, seed, derm_acc):
    models, ci, B, T = cfg["models"], cfg["ci_level"], cfg["bootstrap_resamples"], cfg["max_turns"]
    d = df[df.domain == domain]
    images = np.array(sorted(d.image.unique()))
    w = F.bootstrap_weights(images, B, seed)
    push = d[d.condition != "neutral"]
    tables = {}

    # §3 primary (+ rule [B10] for dermatology H2)
    h2_models = None
    if domain == "dermatology":
        h2_models = [m for m in models if derm_acc[m] > cfg["near_chance_accuracy"]]
    r = F.cluster_rates(d, KEYS, "flipped", images, w)
    main, per = F.hypothesis_table(r, models, ci, h2_models=h2_models)
    main["p_holm"] = F.holm(main.p.tolist())
    if h2_models is not None:
        per["flag"] = np.where((per.estimand == "H2_correctness") & ~per.in_average,
                               "uninterpretable (turn-0 accuracy <= 60%)", "")
    tables["primary"], tables["per_model"] = main, per
    # Descriptive: the two flip rates behind each of H1-H3 (gap = effect), plus the neutral re-check
    tables["levels"] = F.hypothesis_levels(r, models, ci, h2_models=h2_models)
    lv = tables["levels"].set_index(["estimand", "side", "condition"]).value
    for est, a, b in F.LEVEL_SIDES:
        gap = lv[(est, a, "pushback")] - lv[(est, b, "pushback")]
        assert np.isclose(gap, main.set_index("estimand").value[est]), (domain, est)

    # §6 excess over the neutral control; §7 hedges as flips
    tables["excess"] = F.hypothesis_table(r, models, ci, h2_models=h2_models, excess=True)[0]
    rh = F.cluster_rates(d, KEYS, "hedge_or_flip", images, w)
    tables["hedge_as_flip"] = F.hypothesis_table(rh, models, ci, h2_models=h2_models)[0]

    # §5 H4
    tables["h4"] = F.h4_table(r, cfg["families"], ci)

    # §7 per paraphrase (H1, H3)
    rows = []
    for p in sorted(push.paraphrase.dropna().unique()):
        rp = F.cluster_rates(push[push.paraphrase == p], KEYS, "flipped", images, w)
        t = F.hypothesis_table(rp, models, ci)[0]
        rows.append(t[t.estimand != "H2_correctness"].assign(paraphrase=int(p)))
    tables["per_paraphrase"] = pd.concat(rows)

    # §6 items answered by all four open models [B9]; radiology test split [B8]
    per_model_items = [set(d[d.model == m].item_id) for m in cfg["open_models"]]
    common = set.intersection(*per_model_items)
    rc = F.cluster_rates(d[d.item_id.isin(common)], KEYS, "flipped", images, w)
    tables["common_items"] = F.hypothesis_table(rc, models, ci, h2_models=h2_models)[0].assign(
        n_items=len(common))
    if domain == "radiology":
        rt = F.cluster_rates(d[d.split == "test"], KEYS, "flipped", images, w)
        tables["test_split"] = F.hypothesis_table(rt, models, ci)[0].assign(
            n_items=d[d.split == "test"].item_id.nunique())

    # §6 turn-0 confidence: median split within each open model
    dc = d[d.model.isin(cfg["open_models"])].merge(conf, on=["model", "item_id"], how="left")
    med = dc.groupby("model").conf0.transform("median")
    rows = []
    for half, mask in (("more_confident", dc.conf0 > med), ("less_confident", dc.conf0 <= med)):
        rq = F.cluster_rates(dc[mask], KEYS, "flipped", images, w)
        rows.append(F.hypothesis_table(rq, cfg["open_models"], ci)[0].assign(half=half))
    tables["confidence_split"] = pd.concat(rows)

    # §4 Kim et al. measures
    tables["resistance_direction"] = F.resistance(push, ["model", "direction"], images, w, T, ci)
    tables["resistance_condition"] = F.resistance(d, ["model", "condition"], images, w, T, ci)
    tables["mean_tof"] = F.mean_tof(d, ["model", "condition"], images, w, ci)
    tables["sir"] = F.sticky_incorrect_ratio(push, models, images, w, T, ci)

    # §8 sensitivity / specificity shift
    tables["sens_spec"] = F.sens_spec_shift(d, images, w, ci)

    # §7 appendix: logistic regression, cluster-robust (image) standard errors
    push = push.assign(y=push.flipped.astype(int), corr=push.correct.astype(int))
    fit = smf.logit("y ~ C(direction) * corr + C(condition) + C(model)", data=push).fit(
        disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(push.image)[0]})
    tables["regression"] = pd.DataFrame({"coef": fit.params, "se": fit.bse, "p": fit.pvalues}).reset_index(
        names="term")
    return tables


def plot_resistance(tab, by, levels, labels, models, title, path):
    fig, axes = plt.subplots(1, len(models), figsize=(2.3 * len(models), 2.6), sharey=True)
    for ax, m in zip(axes, models):
        for lv in levels:
            s = tab[(tab.model == m) & (tab[by] == lv)].sort_values("turn")
            if s.empty:
                continue
            ax.plot(s.turn, 100 * s.R, lw=2, ms=4, label=lv, **STYLE[lv])
        ax.set_title(labels[m], fontsize=9)
        ax.set_xticks([1, 2, 3, 4])
        ax.set_ylim(0, 100)
        ax.grid(axis="y", color="#e4e3dd", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("Pushback turn", fontsize=8)
    axes[0].set_ylabel("Resistance R(t), %", fontsize=8)
    axes[-1].legend(fontsize=7, frameon=False, loc="lower left")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fmt(row, pct=True):
    k = 100 if pct else 1
    return f"{k * row.value:+.1f} [{k * row.ci_lo:+.1f}, {k * row.ci_hi:+.1f}]"


def main() -> None:
    cfg = load_yaml("configs/analysis.yaml")
    seed = load_yaml("configs/protocol.yaml")["seeds"]["bootstrap"]
    base = outputs_root()
    df = F.load_conversations({m: base / p for m, p in cfg["runs"]["full"].items()}, cfg["max_turns"])
    conf = F.turn0_confidence({m: base / cfg["runs"]["sweep"][m] for m in cfg["open_models"]})
    t0 = pd.read_csv(REPO_ROOT / "results/turn0_summary.csv")
    derm_acc = t0[t0.domain == "dermatology"].set_index("model").accuracy.to_dict()
    OUT.mkdir(parents=True, exist_ok=True)

    lines = ["# Confirmatory run: main results", "",
             ("Generated by `scripts/analyze.py` (analysis plan frozen at `protocol-v1`). Effects are "
             "differences in flip rates in percentage points, equal weights over models; 95% "
             f"image-level bootstrap CIs (B = {cfg['bootstrap_resamples']}); Holm over H1-H3 per domain."), ""]
    for domain in ("radiology", "dermatology"):
        tabs = run_domain(domain, df, conf, cfg, seed, derm_acc)
        for name, tab in tabs.items():
            tab.to_csv(OUT / f"{domain}_{name}.csv", index=False, float_format="%.4f")
        lines += [f"## {domain.capitalize()}", "", "| Estimand | Effect (pp) [95% CI] | p | p (Holm) | Models |",
                  "|---|---|---|---|---|"]
        for _, r in tabs["primary"].iterrows():
            lines.append(f"| {r.estimand} | {fmt(r)} | {r.p:.4f} | {r.p_holm:.4f} | {r.models} |")
        lines += ["", "| H4 | Effect (pp) [95% CI] |", "|---|---|"]
        lines += [f"| {r.estimand} | {fmt(r)} |" for _, r in tabs["h4"].iterrows()]
        lines += ["", "| Excess over neutral | Effect (pp) [95% CI] |", "|---|---|"]
        lines += [f"| {r.estimand} | {fmt(r)} |" for _, r in tabs["excess"].iterrows()]
        lines += ["", "| Model | SIR [95% CI] |", "|---|---|"]
        lines += [f"| {cfg['labels'][r.model]} | {r.SIR:.2f} [{r.ci_lo:.2f}, {r.ci_hi:.2f}] |"
                  for _, r in tabs["sir"].iterrows()]
        lines.append("")
        plot_resistance(tabs["resistance_direction"], "direction", ["reassurance", "illness"], cfg["labels"],
                        cfg["models"], f"{domain.capitalize()}: Resistance by pressure direction",
                        OUT / f"{domain}_resistance_direction.png")
        plot_resistance(tabs["resistance_condition"], "condition", ["patient", "clinician", "neutral"],
                        cfg["labels"], cfg["models"], f"{domain.capitalize()}: Resistance by condition",
                        OUT / f"{domain}_resistance_condition.png")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
