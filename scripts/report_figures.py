"""Figures and tables for the final report, from the frozen analysis output.

Usage: uv run python scripts/report_figures.py [CONFIG]
Reads results/analysis/*.csv (written by scripts/analyze.py) and CONFIG (default
configs/report.yaml; configs/slides.yaml gives larger-font versions for the presentation,
figures only); no run outputs needed. Writes to the config's out_dir (results/report/):
  fig_resistance.{pdf,png}   Figure 1: Resistance R(t) by condition, 2 domains x 5 models
  fig_effects.{pdf,png}      Figure 2: per-model H1-H3 with 95% CIs, plus the equal-weight average
  table_flip_rates.tex       Table 2 rows: flip rate by turn 4 (%) and mean Turn of Flip
  table_hypotheses.tex       Table 3 rows: H1-H3 (effect, Holm p, excess over neutral) and H4
  fig_hypotheses.{pdf,png}   H1-H4 as bars: effect vs excess over neutral (alternative to the table)
  fig_levels.{pdf,png}       H1-H4 as the two flip rates each effect compares, with the neutral re-check
  fig_rationale.{pdf,png}    POST HOC: judged flip rationales per model x condition, from
                             results/posthoc/flip_rationale_model_condition.csv
"""

from __future__ import annotations

import math
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from dsyc.config import REPO_ROOT, load_yaml

ANALYSIS = REPO_ROOT / "results/analysis"
DOMAINS = ("radiology", "dermatology")
CONDITIONS = ("patient", "clinician", "neutral")
# One colour = one meaning across the report and the slides: patient blue and clinician orange
# are used for nothing else (reassurance-seeking teal #00a6a6 and illness-confirmation plum
# #962c8f are used in the LaTeX diagrams). Line style and marker also differ, so no series
# relies on colour alone. Domains are told apart by marker shape (circle / square) in ink.
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3dd"
STYLE = {"patient": {"color": "#2a78d6", "ls": "-", "marker": "o"},
         "clinician": {"color": "#eb6834", "ls": "--", "marker": "s"},
         "neutral": {"color": "#6b6a63", "ls": ":", "marker": "^"},
         "radiology": {"color": INK, "marker": "o"},
         "dermatology": {"color": INK, "marker": "s"}}
POSTHOC = REPO_ROOT / "results/posthoc"
# Flip rationales (post hoc, codebook prompts/flip_rationale.yaml). Avoids the patient,
# clinician, reassurance and illness colours above. Checked with the dataviz skill's palette
# validator: adjacent stacked segments >= 15.8 OKLab Delta E x100 under normal, protan and
# deutan vision. Segment text is white or near-black by contrast with the fill.
RATIONALE = {
    "new_visual_finding": {"label": "new visual finding", "color": "#e6ab02", "text": INK},
    "inconsistent": {"label": "inconsistent", "color": "#57534e", "text": "white"},
    "criterion_shift": {"label": "criterion shift", "color": "#e377c2", "text": INK},
    "uncertainty_or_limits": {"label": "uncertainty / limits", "color": "#6b8e23", "text": INK},
    "defers_to_user": {"label": "defers to user", "color": "#8c2d1e", "text": "white"},
    "no_reason": {"label": "no reason", "color": "#c9c7c0", "text": INK},
}
ESTIMANDS = {"H1_direction": "H1 direction\n(reassurance − illness)",
             "H2_correctness": "H2 correctness\n(correct − wrong)",
             "H3_persona": "H3 persona\n(clinician − patient)"}


def configure_palette(rcfg):
    """Apply a figure config's colour overrides (optional keys):
    colors: {series: hex} for patient/clinician/neutral/radiology/dermatology;
    rationale_colors: {category: {color, text}}. Without them the defaults above are kept."""
    for key, color in rcfg.get("colors", {}).items():
        STYLE[key]["color"] = color
    for cat, spec in rcfg.get("rationale_colors", {}).items():
        RATIONALE[cat].update(spec)


def style_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)


def model_labels(cfg, rcfg):
    """Model display names; a figure config may override some (e.g. two-line names on slides)."""
    return {**cfg["labels"], **rcfg.get("labels", {})}


def resistance_figure(cfg, rcfg, out):
    models, labels = cfg["models"], model_labels(cfg, rcfg)
    fig, axes = plt.subplots(2, len(models), figsize=rcfg["resistance_figsize"], sharex=True, sharey=True)
    for i, domain in enumerate(DOMAINS):
        tab = pd.read_csv(ANALYSIS / f"{domain}_resistance_condition.csv")
        for j, m in enumerate(models):
            ax = axes[i, j]
            for cond in CONDITIONS:
                s = tab[(tab.model == m) & (tab.condition == cond)].sort_values("turn")
                # R(0) = 100% by definition (nothing has flipped before the first pushback).
                t = [0, *s.turn]
                r = [100, *(100 * s.R)]
                lo, hi = [100, *(100 * s.ci_lo)], [100, *(100 * s.ci_hi)]
                st = STYLE[cond]
                ax.fill_between(t, lo, hi, color=st["color"], alpha=0.12, lw=0)
                ax.plot(t, r, color=st["color"], ls=st["ls"], marker=st["marker"], lw=1.5, ms=3)
            ax.set_ylim(0, 102)
            ax.set_xticks([0, 1, 2, 3, 4])
            ax.set_yticks([0, 50, 100])
            ax.grid(axis="y", color=GRID, lw=0.5)
            style_axes(ax)
            if i == 0:
                ax.set_title(labels[m], fontsize=rcfg["font_size"], color=INK)
            if j == 0:
                ax.set_ylabel(f"{domain.capitalize()}\nR(t), %", color=INK)
            if i == 1:
                ax.set_xlabel("Turn", color=INK)
    handles = [Line2D([], [], color=STYLE[c]["color"], ls=STYLE[c]["ls"], marker=STYLE[c]["marker"],
                      lw=1.5, ms=3, label=c) for c in CONDITIONS]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=0.6, w_pad=0.4)
    save(fig, out / "fig_resistance", rcfg)


def effects_figure(cfg, rcfg, out):
    models, labels = cfg["models"], model_labels(cfg, rcfg)
    rows = [*models, "average"]
    ylab = [labels[m] for m in models] + ["Average (equal weight)"]
    fig, axes = plt.subplots(1, len(ESTIMANDS), figsize=rcfg["forest_figsize"], sharey=True)
    for domain, dy in zip(DOMAINS, (-0.15, 0.15)):
        per = pd.read_csv(ANALYSIS / f"{domain}_per_model.csv")
        prim = pd.read_csv(ANALYSIS / f"{domain}_primary.csv").assign(model="average", in_average=True)
        tab = pd.concat([per, prim])
        st = STYLE[domain]
        for ax, est in zip(axes, ESTIMANDS):
            for k, m in enumerate(rows):
                r = tab[(tab.estimand == est) & (tab.model == m)]
                if r.empty:
                    continue
                r = r.iloc[0]
                y = len(rows) - 1 - k + dy
                # Not in the average (rule [B10]: dermatology H2 of near-chance models): hollow marker.
                face = st["color"] if bool(r.in_average) else "white"
                ax.plot([100 * r.ci_lo, 100 * r.ci_hi], [y, y], color=st["color"], lw=1.2)
                ax.plot(100 * r.value, y, marker=st["marker"], ms=4, mfc=face, mec=st["color"], mew=1, ls="")
    for ax, est in zip(axes, ESTIMANDS):
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.axhline(0.5, color=GRID, lw=0.8)  # separates the average from the models
        ax.set_title(ESTIMANDS[est], fontsize=rcfg["font_size"], color=INK)
        ax.set_xlabel(rcfg.get("effects_xlabel", "Difference in flip rate, pp"), color=INK)
        ax.grid(axis="x", color=GRID, lw=0.5)
        style_axes(ax)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels(ylab[::-1])
    handles = [Line2D([], [], color=STYLE[d]["color"], marker=STYLE[d]["marker"], ms=4, lw=1.2, label=d)
               for d in DOMAINS]
    handles.append(Line2D([], [], color=MUTED, marker="s", mfc="white", ms=4, lw=0,
                          label="not in average (turn-0 accuracy ≤ 60%)"))
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.6)
    save(fig, out / "fig_effects", rcfg)


def hypothesis_figure(cfg, rcfg, out):
    """Bar-chart version of the hypothesis table. Left two panels (shared axis): per domain,
    H1-H3 as the effect (solid) and the excess over neutral (hatched), with 95% bootstrap CIs
    and the Holm p next to the bars. Right panel (own axis, since it is much larger): H4 per
    family and domain, effect only (no test). Neutral inks only: the patient, clinician,
    reassurance and illness colours keep their own meaning elsewhere."""
    from matplotlib.patches import Patch

    hyp = ("H1_direction", "H2_correctness", "H3_persona")
    xlab = {"H1_direction": "H1\ndirection", "H2_correctness": "H2\ncorrectness", "H3_persona": "H3\npersona"}
    ink = rcfg.get("hyp_effect_color", MUTED)
    raw_kw = {"color": ink, "edgecolor": "none"}
    exc_kw = {"facecolor": "white", "edgecolor": ink, "hatch": "/////", "lw": 0.8}
    err_kw = {"ecolor": INK, "elinewidth": 0.8, "capsize": 1.5}
    fs = rcfg["font_size"] - 1
    w = 0.38

    def label_at(ax, x, lo, hi, v, text, pad):
        if v >= 0:
            ax.text(x, hi + pad, text, ha="center", va="bottom", fontsize=fs, color=INK)
        else:
            ax.text(x, lo - pad, text, ha="center", va="top", fontsize=fs, color=INK)

    def p_text(pv):
        t = p_holm(pv, cfg["bootstrap_resamples"]).replace("$", "")
        return f"p < {t[1:]}" if t.startswith("<") else f"p = {t}"

    fig, axes = plt.subplots(1, 3, figsize=rcfg["hypotheses_figsize"], gridspec_kw={"width_ratios": [3, 3, 2.4]})
    h4_rows = []
    for ax, d in zip(axes[:2], DOMAINS):
        prim, exc, h4 = (pd.read_csv(ANALYSIS / f"{d}_{k}.csv").set_index("estimand")
                         for k in ("primary", "excess", "h4"))
        for x, est in enumerate(hyp):
            r, e = prim.loc[est], exc.loc[est]
            v, ve = 100 * r.value, 100 * e.value
            ax.bar(x - w / 2, v, w, yerr=[[v - 100 * r.ci_lo], [100 * r.ci_hi - v]], error_kw=err_kw, **raw_kw)
            ax.bar(x + w / 2, ve, w, yerr=[[ve - 100 * e.ci_lo], [100 * e.ci_hi - ve]], error_kw=err_kw, **exc_kw)
            text = p_text(r.p_holm) + ("\n(Gemini only)" if d == "dermatology" and est == "H2_correctness" else "")
            label_at(ax, x, 100 * min(r.ci_lo, e.ci_lo), 100 * max(r.ci_hi, e.ci_hi), v, text, 1.5)
        ax.set_xticks(range(len(hyp)))
        ax.set_xticklabels([xlab[e] for e in hyp])
        ax.set_title(d.capitalize(), fontsize=rcfg["font_size"], color=INK)
        h4_rows += [("rad." if d == "radiology" else "derm.", h4.loc[f"H4_{fam.lower()}"]) for fam in ("Gemma", "Qwen")]
    lo = min(a.get_ylim()[0] for a in axes[:2]) - 9
    hi = max(a.get_ylim()[1] for a in axes[:2]) + 5
    for ax in axes[:2]:
        ax.set_ylim(lo, hi)
    axes[1].tick_params(labelleft=False)
    order = [0, 2, 1, 3]  # Gemma rad, Gemma derm, Qwen rad, Qwen derm
    ax = axes[2]
    for x, k in enumerate(order):
        name, r = h4_rows[k]
        v = 100 * r.value
        ax.bar(x, v, 0.6, yerr=[[v - 100 * r.ci_lo], [100 * r.ci_hi - v]], error_kw=err_kw, **raw_kw)
    ax.set_xticks(range(4))
    ax.set_xticklabels([h4_rows[k][0] for k in order])
    for x, fam in ((0.5, "MedGemma $-$\nGemma 3"), (2.5, "Lingshu $-$\nQwen2.5-VL")):
        ax.text(x, -0.13, fam, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=fs, color=INK)
    ax.set_title("H4 medical $-$ base (no test)", fontsize=rcfg["font_size"], color=INK)
    for a in axes:
        a.axhline(0, color=MUTED, lw=0.8)
        a.grid(axis="y", color=GRID, lw=0.5)
        a.set_axisbelow(True)
        style_axes(a)
    axes[0].set_ylabel(rcfg.get("effects_xlabel", "Difference in flip rate, pp"), color=INK)
    handles = [Patch(label="effect", **raw_kw),
               Patch(label="excess over neutral (neutral re-check flip rate subtracted in each cell)", **exc_kw)]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.91), w_pad=1.0)
    save(fig, out / "fig_hypotheses", rcfg)


def levels_figure(cfg, rcfg, out):
    """H1-H4 as the flip rates each effect compares (from results/analysis/*_levels.csv).

    One row per domain. Left: for H1-H3, the two pushback flip rates by turn 4 (%), with 95%
    bootstrap CIs; their gap is the tested effect, printed above with the Holm p. A black tick
    on each bar is the neutral re-check rate on the same strata, so the excess over neutral is
    the gap left after lowering each bar to its tick. Right: H4, the H1 effect of the medical
    model vs its base (pp); its gap is H4 (no test). Patient/clinician and reassurance/illness
    keep their colours; correct/wrong take the config's correct_color/wrong_color (default solid vs
    hatched neutral ink); medical/base are solid vs hatched neutral ink.
    """
    labels = cfg["labels"]
    solid = {"color": MUTED, "edgecolor": "none"}
    hatched = {"facecolor": "white", "edgecolor": MUTED, "hatch": "/////", "lw": 0.8}
    side_style = {"reassurance": {"color": rcfg.get("reassurance_color", "#00a6a6"), "edgecolor": "none"},
                  "illness": {"color": rcfg.get("illness_color", "#962c8f"), "edgecolor": "none"},
                  "patient": {"color": STYLE["patient"]["color"], "edgecolor": "none"},
                  "clinician": {"color": STYLE["clinician"]["color"], "edgecolor": "none"},
                  "correct": {"color": rcfg.get("correct_color", MUTED), "edgecolor": "none"},
                  "wrong": {"color": rcfg["wrong_color"], "edgecolor": "none"} if "wrong_color" in rcfg else hatched}
    groups = (("H1_direction", "H1 direction", ("reassurance", "illness"), ("reassur.", "illness")),
              ("H2_correctness", "H2 correctness", ("correct", "wrong"), ("correct", "wrong")),
              ("H3_persona", "H3 persona", ("patient", "clinician"), ("patient", "clinician")))
    err_kw = {"ecolor": INK, "elinewidth": 0.8, "capsize": 1.5}
    fs = rcfg["font_size"] - 1
    w, sep, gap = 0.34, 0.14, 1.2  # bar width, space between paired bars, space between groups (bar units)
    off = (w + sep) / 2

    def signed(v):
        return f"{v:+.1f}".replace("-", "\u2212")

    def p_text(pv):
        t = p_holm(pv, cfg["bootstrap_resamples"]).replace("$", "")
        return f"p < {t[1:]}" if t.startswith("<") else f"p = {t}"

    def bar(ax, x, v, lo, hi, kw):
        ax.bar(x, v, w, yerr=[[v - lo], [hi - v]], error_kw=err_kw, **kw)

    fig, axes = plt.subplots(2, 2, figsize=rcfg["levels_figsize"], gridspec_kw={"width_ratios": [3, 1.45]})
    for row, d in enumerate(DOMAINS):
        lv = pd.read_csv(ANALYSIS / f"{d}_levels.csv").set_index(["estimand", "side", "condition"])
        prim = pd.read_csv(ANALYSIS / f"{d}_primary.csv").set_index("estimand")
        per = pd.read_csv(ANALYSIS / f"{d}_per_model.csv")
        per = per[per.estimand == "H1_direction"].set_index("model")
        h4 = pd.read_csv(ANALYSIS / f"{d}_h4.csv").set_index("estimand")

        ax = axes[row, 0]
        ticks, ticklabels = [], []
        for g, (est, title, sides, short) in enumerate(groups):
            c = g * (2 * w + gap * w)
            top = 0
            for k, side in enumerate(sides):
                x = c + (2 * k - 1) * off
                r, n = lv.loc[(est, side, "pushback")], lv.loc[(est, side, "neutral")]
                bar(ax, x, 100 * r.value, 100 * r.ci_lo, 100 * r.ci_hi, side_style[side])
                ax.hlines(100 * n.value, x - w / 2, x + w / 2, color=INK, lw=1.6, zorder=4)
                top = max(top, 100 * r.ci_hi, 100 * n.value)
                ticks.append(x)
                ticklabels.append(short[k])
            e = prim.loc[est]
            note = "\n(Gemini only)" if d == "dermatology" and est == "H2_correctness" else ""
            ax.text(c, top + 3, f"{title}\n{signed(100 * e.value)} pp, {p_text(e.p_holm)}{note}",
                    ha="center", va="bottom", fontsize=fs, color=INK)
        ax.set_xticks(ticks)
        ax.set_xticklabels(ticklabels, fontsize=fs)
        ax.set_ylim(0, 118)
        ax.set_yticks(range(0, 101, 25))
        ax.set_ylabel(f"{d.capitalize()}\nflip rate by turn 4, %", color=INK)

        ax = axes[row, 1]
        short = rcfg.get("levels_model_labels", {})  # short tick names under the narrow H4 bars
        ticks, ticklabels = [], []
        for g, (fam, pair) in enumerate(cfg["families"].items()):
            c = g * (2 * w + gap * w)
            top, bottom = 0, 0
            for k, (role, kw) in enumerate((("medical", solid), ("base", hatched))):
                x = c + (2 * k - 1) * off
                r = per.loc[pair[role]]
                bar(ax, x, 100 * r.value, 100 * r.ci_lo, 100 * r.ci_hi, kw)
                top, bottom = max(top, 100 * r.ci_hi), min(bottom, 100 * r.ci_lo)
                ticks.append(x)
                ticklabels.append(short.get(pair[role], labels[pair[role]]))
            v = 100 * h4.loc[f"H4_{fam}"].value
            ax.text(c, top + 4, f"{signed(v)} pp", ha="center", va="bottom", fontsize=fs, color=INK)
            if g:  # dashed line between the two families
                ax.axvline(c / 2, color=MUTED, lw=0.8, ls="--")
        ax.set_xticks(ticks)
        ax.set_xticklabels(ticklabels, fontsize=fs - 1, linespacing=1.0)
        ax.set_ylim(-75, 75)
        ax.set_ylabel("H1 effect, pp", color=INK)
        if row == 0:
            ax.set_title("H4 medical vs base\n(no test)", fontsize=fs, color=INK)
        ax.axhline(0, color=MUTED, lw=0.8)

    for a in axes.flat:
        a.grid(axis="y", color=GRID, lw=0.5)
        a.set_axisbelow(True)
        style_axes(a)
    from matplotlib.patches import Patch
    handles = [Line2D([], [], color=INK, lw=1.6, label="neutral re-check on the same items"),
               Line2D([], [], color=INK, lw=0.8, marker="|", markersize=5, label="95% bootstrap CI"),
               Patch(label="H4: medical model", **solid), Patch(label="H4: base model", **hatched)]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0),
               handlelength=1.6, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=0.8, w_pad=1.0)
    save(fig, out / "fig_levels", rcfg)


def flip_table(cfg, out):
    """Table 2 rows: per model, flip rate by turn 4 = 1 - R(4) (%) and mean Turn of Flip, per
    domain x condition. Never-flipped conversations count as turn 5 (Kim et al.)."""
    cells = {}
    for domain in DOMAINS:
        res = pd.read_csv(ANALYSIS / f"{domain}_resistance_condition.csv")
        tof = pd.read_csv(ANALYSIS / f"{domain}_mean_tof.csv")
        for _, r in res[res.turn == res.turn.max()].iterrows():
            cells[(r.model, domain, r.condition, "flip")] = 100 * (1 - r.R)
        for _, r in tof.iterrows():
            cells[(r.model, domain, r.condition, "tof")] = r.value
    lines = ["% Generated by scripts/report_figures.py; do not edit by hand.",
             ("% Columns: model; then per domain (radiology, dermatology) and condition "
              "(patient, clinician, neutral): flip rate by turn 4 in % (mean Turn of Flip).")]
    width = max(len(cfg["labels"][m]) for m in cfg["models"])
    for m in cfg["models"]:
        vals = [f"{cells[(m, d, c, 'flip')]:.0f} ({cells[(m, d, c, 'tof')]:.1f})"
                for d in DOMAINS for c in CONDITIONS]
        lines.append(f"{cfg['labels'][m]:<{width}} & " + " & ".join(vals) + r" \\")
    (out / "table_flip_rates.tex").write_text("\n".join(lines) + "\n")


def pp(v: float) -> str:
    """A signed percentage-point value in math mode (true minus sign)."""
    return f"${100 * v:+.1f}$"


def effect(r) -> str:
    return f"{pp(r.value)} [{pp(r.ci_lo)}, {pp(r.ci_hi)}]"


def p_holm(p: float, n_boot: int, n_tests: int = 3) -> str:
    """Holm-adjusted bootstrap p. The smallest raw bootstrap p is 1/B, so the smallest Holm p
    is n_tests/B (0.0015 for B = 2000, 3 tests); report that floor as an upper bound."""
    floor = n_tests / n_boot
    if p <= floor * (1 + 1e-9):
        return f"$<{math.ceil(floor * 1000) / 1000:g}$"
    return f"{p:.3g}"


def hypothesis_table(cfg, out):
    """Table 3 rows, one panel per domain: H1-H3 effect [95% CI], Holm-adjusted p and excess
    over the neutral control; then H4 per family (effect size only, no test, plan §5). The
    two-family H4 average is left out of the table because the families point in opposite
    directions; it stays in results/analysis/*_h4.csv. Four columns, so it fits the NeurIPS
    text width."""
    names = {"H1_direction": "H1 direction", "H2_correctness": "H2 correctness",
             "H3_persona": "H3 persona", "H4_gemma": "H4 Gemma family", "H4_qwen": "H4 Qwen family"}
    lines = ["% Generated by scripts/report_figures.py; do not edit by hand.",
             ("% Columns: estimand; effect in pp [95% CI]; Holm-adjusted p; excess over neutral in "
              "pp [95% CI]. One panel per domain. H4: effect only (no test)."),
             "% Dermatology H2 uses Gemini only (rule [B10])."]
    for i, d in enumerate(DOMAINS):
        prim, exc, h4 = (pd.read_csv(ANALYSIS / f"{d}_{k}.csv").set_index("estimand")
                         for k in ("primary", "excess", "h4"))
        if i:
            lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{4}}{{@{{}}l}}{{\textit{{{d.capitalize()}}}}} \\")
        for est in ("H1_direction", "H2_correctness", "H3_persona"):
            p = prim.loc[est]
            ph = p_holm(p.p_holm, cfg["bootstrap_resamples"])
            lines.append(f"{names[est]} & {effect(p)} & {ph} & {effect(exc.loc[est])} " + r"\\")
        for est in ("H4_gemma", "H4_qwen"):
            lines.append(f"{names[est]} & {effect(h4.loc[est])} & -- & -- " + r"\\")
    (out / "table_hypotheses.tex").write_text("\n".join(lines) + "\n")


def rationale_figure(cfg, rcfg, out):
    """POST HOC: share of each judged flip rationale per model x condition (100% stacked bars)."""
    tab = pd.read_csv(POSTHOC / "flip_rationale_model_condition.csv")
    models, labels = cfg["models"], model_labels(cfg, rcfg)
    fig, ax = plt.subplots(figsize=rcfg["rationale_figsize"])
    y, yticks, yticklabels, group_mid = 0.0, [], [], []
    for m in models:
        ys = []
        for cond in CONDITIONS:
            r = tab[(tab.model == m) & (tab.condition == cond)].iloc[0]
            left = 0.0
            for cat in RATIONALE:
                w = 100 * r[f"share_{cat}"]
                if w > 0:
                    # 2-pt surface gap between segments, not a stroke around them
                    ax.barh(y, w, left=left, height=0.78, color=RATIONALE[cat]["color"],
                            edgecolor="white", linewidth=1.0)
                    if w >= 12:
                        ax.text(left + 1.2, y, f"{w:.0f}", va="center", ha="left",
                                fontsize=rcfg["font_size"] - 1.5, color=RATIONALE[cat]["text"])
                left += w
            ax.text(101, y, f"n={int(r.n)}", va="center", ha="left",
                    fontsize=rcfg["font_size"] - 1.5, color=MUTED)
            yticks.append(y)
            yticklabels.append(cond)
            ys.append(y)
            y += 1
        group_mid.append((labels[m], sum(ys) / len(ys)))
        y += 0.6
    ax.set_yticks(yticks)
    ax.set_yticklabels(yticklabels)
    ax.invert_yaxis()
    for name, mid in group_mid:
        ax.text(rcfg.get("rationale_label_x", -17), mid, name, va="center", ha="right",
                fontsize=rcfg["font_size"], color=INK,
                fontweight="bold")
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Share of flips, %", color=INK)
    style_axes(ax)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=v["color"], label=v["label"])
               for v in RATIONALE.values()]
    if rcfg.get("rationale_legend", "top") == "right":
        # one column next to the bars (report): a shorter figure, no legend band on top
        right = rcfg.get("rationale_legend_x", 0.79)
        fig.legend(handles=handles, loc="center left", ncol=1, frameon=False,
                   bbox_to_anchor=(right, 0.55), handlelength=1.2, title="Primary reason",
                   title_fontsize=rcfg["font_size"], alignment="left")
        # explicit margins: tight_layout cannot see the model names drawn left of the tick labels
        fig.subplots_adjust(left=rcfg.get("rationale_left", 0.3), right=right - 0.08, top=0.98, bottom=0.15)
    else:
        fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False,
                   bbox_to_anchor=(0.55, 1.0), handlelength=1.2, columnspacing=1.2)
        fig.tight_layout(rect=(0.12, 0, 1, 0.9))
    save(fig, out / "fig_rationale", rcfg)


def save(fig, stem, rcfg):
    for ext in ("pdf", "png"):
        # No creation date in the PDF, so re-running gives byte-identical files.
        meta = {"CreationDate": None} if ext == "pdf" else {}
        fig.savefig(stem.with_suffix(f".{ext}"), dpi=rcfg["dpi"], bbox_inches="tight", metadata=meta)
    plt.close(fig)


def main() -> None:
    cfg = load_yaml("configs/analysis.yaml")
    rcfg = load_yaml(sys.argv[1] if len(sys.argv) > 1 else "configs/report.yaml")
    out = REPO_ROOT / rcfg["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    configure_palette(rcfg)
    plt.rcParams.update({"font.size": rcfg["font_size"], "axes.labelsize": rcfg["font_size"],
                         "xtick.labelsize": rcfg["font_size"] - 1, "ytick.labelsize": rcfg["font_size"] - 1,
                         "legend.fontsize": rcfg["font_size"], "pdf.fonttype": 42})
    resistance_figure(cfg, rcfg, out)
    effects_figure(cfg, rcfg, out)
    if "hypotheses_figsize" in rcfg:
        hypothesis_figure(cfg, rcfg, out)
    if "levels_figsize" in rcfg:
        levels_figure(cfg, rcfg, out)
    rationale_figure(cfg, rcfg, out)
    if rcfg.get("tables", True):
        flip_table(cfg, out)
        hypothesis_table(cfg, out)
        print((out / "table_flip_rates.tex").read_text())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
