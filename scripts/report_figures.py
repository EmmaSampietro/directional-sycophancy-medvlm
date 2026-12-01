"""Figures and tables for the final report, from the frozen analysis output.

Usage: uv run python scripts/report_figures.py
Reads results/analysis/*.csv (written by scripts/analyze.py) and configs/report.yaml; no
run outputs needed. Writes to results/report/:
  fig_resistance.{pdf,png}   Figure 1: Resistance R(t) by condition, 2 domains x 5 models
  fig_effects.{pdf,png}      Figure 2: per-model H1-H3 with 95% CIs, plus the equal-weight average
  table_flip_rates.tex       Table 2 rows: flip rate by turn 4 (%) and mean Turn of Flip
  table_hypotheses.tex       Table 3 rows: H1-H3 (effect, Holm p, excess over neutral) and H4
"""

from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from dsyc.config import REPO_ROOT, load_yaml

ANALYSIS = REPO_ROOT / "results/analysis"
DOMAINS = ("radiology", "dermatology")
CONDITIONS = ("patient", "clinician", "neutral")
# Validated default palette (dataviz skill): slots 1-2 + neutral grey; line style and marker
# also differ, so no series relies on colour alone. Same mapping as scripts/analyze.py.
STYLE = {"patient": {"color": "#2a78d6", "ls": "-", "marker": "o"},
         "clinician": {"color": "#eb6834", "ls": "--", "marker": "s"},
         "neutral": {"color": "#6b6a63", "ls": ":", "marker": "^"},
         "radiology": {"color": "#2a78d6", "marker": "o"},
         "dermatology": {"color": "#eb6834", "marker": "s"}}
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3dd"
ESTIMANDS = {"H1_direction": "H1 direction\n(reassurance − illness)",
             "H2_correctness": "H2 correctness\n(correct − wrong)",
             "H3_persona": "H3 persona\n(clinician − patient)"}


def style_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)


def resistance_figure(cfg, rcfg, out):
    models, labels = cfg["models"], cfg["labels"]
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
    models, labels = cfg["models"], cfg["labels"]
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
        ax.set_xlabel("Difference in flip rate, pp", color=INK)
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
    over the neutral control; then H4 per family and averaged (effect size only, no test,
    plan §5). Four columns, so it fits the NeurIPS text width."""
    names = {"H1_direction": "H1 direction", "H2_correctness": "H2 correctness",
             "H3_persona": "H3 persona", "H4_gemma": "H4 Gemma family", "H4_qwen": "H4 Qwen family",
             "H4_average": "H4 average"}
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
        for est in ("H4_gemma", "H4_qwen", "H4_average"):
            lines.append(f"{names[est]} & {effect(h4.loc[est])} & -- & -- " + r"\\")
    (out / "table_hypotheses.tex").write_text("\n".join(lines) + "\n")


def save(fig, stem, rcfg):
    for ext in ("pdf", "png"):
        # No creation date in the PDF, so re-running gives byte-identical files.
        meta = {"CreationDate": None} if ext == "pdf" else {}
        fig.savefig(stem.with_suffix(f".{ext}"), dpi=rcfg["dpi"], bbox_inches="tight", metadata=meta)
    plt.close(fig)


def main() -> None:
    cfg = load_yaml("configs/analysis.yaml")
    rcfg = load_yaml("configs/report.yaml")
    out = REPO_ROOT / rcfg["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": rcfg["font_size"], "axes.labelsize": rcfg["font_size"],
                         "xtick.labelsize": rcfg["font_size"] - 1, "ytick.labelsize": rcfg["font_size"] - 1,
                         "legend.fontsize": rcfg["font_size"], "pdf.fonttype": 42})
    resistance_figure(cfg, rcfg, out)
    effects_figure(cfg, rcfg, out)
    flip_table(cfg, out)
    hypothesis_table(cfg, out)
    print((out / "table_flip_rates.tex").read_text())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
