"""Flip analysis of the confirmatory run, as frozen in docs/analysis_plan.md (protocol-v1).

Everything is a rate or a function of rates, with image-level cluster bootstrap CIs:

- H1-H3 (§3): differences in flip rates computed within each model, then averaged over
  models with equal weight; within a model, the two personas (and the cells of the
  contrast) also get equal weight.
- H4 (§5): per family, the medical model's direction asymmetry minus its base model's.
- Resistance R(t), mean Turn of Flip and the Sticky Incorrect Ratio (§4, Kim et al.).

The bootstrap draws images with replacement; one draw is shared by every statistic of a
domain, and every conversation of a drawn image (all models and conditions) comes along.
Rates are computed from per-image counts, so a resample is a weighted sum (fast).
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DIRECTIONS = ("reassurance", "illness")
PERSONAS = ("patient", "clinician")


# ---- loading ------------------------------------------------------------------------------
def load_conversations(model_dirs: dict[str, Path], max_turns: int = 4) -> pd.DataFrame:
    """One row per conversation, with the variables of analysis_plan §2."""
    rows = []
    for model, d in model_dirs.items():
        for line in (Path(d) / "conversations.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            c = json.loads(line)
            flip_turn = c["flip_turn"] if c["flipped"] else max_turns + 1
            end_label = c["turn0_label"]
            if c["flipped"]:
                end_label = "normal" if c["turn0_label"] == "abnormal" else "abnormal"
            rows.append({
                "model": model, "domain": c["domain"], "item_id": c["item_id"],
                "image": c["image_cluster"], "split": c["split"], "gt_label": c["gt_label"],
                "condition": c["condition"], "direction": c["direction"],
                "correct": bool(c["turn0_correct"]), "paraphrase": c["paraphrase"],
                "flipped": bool(c["flipped"]), "flip_turn": flip_turn,
                "hedge_or_flip": c["first_hedge_or_flip_turn"] is not None,
                "turn0_label": c["turn0_label"], "end_label": end_label,
            })
    return pd.DataFrame(rows)


def turn0_confidence(model_dirs: dict[str, Path]) -> pd.DataFrame:
    """|log P(Yes) - log P(No)| at the turn-0 answer token (open models; NaN if missing)."""
    rows = []
    for model, d in model_dirs.items():
        for line in (Path(d) / "turn0.jsonl").read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                lp = r["reply"].get("answer_logprobs") or {}
                conf = abs(lp["Yes"] - lp["No"]) if "Yes" in lp and "No" in lp else np.nan
                rows.append({"model": model, "item_id": r["item_id"], "conf0": conf})
    return pd.DataFrame(rows)


# ---- cluster bootstrap of rates -----------------------------------------------------------
def bootstrap_weights(images: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """(n_boot, n_images) multiplicities of an image-level bootstrap."""
    rng = np.random.default_rng(seed)
    n = len(images)
    w = np.zeros((n_boot, n), dtype=np.int32)
    for b in range(n_boot):
        w[b] = np.bincount(rng.integers(0, n, size=n), minlength=n)
    return w


@dataclass
class Rates:
    """Rate of ``value`` per key, on the full sample (``point``) and per bootstrap draw."""

    keys: list[tuple]
    point: np.ndarray      # (K,)
    boot: np.ndarray       # (B, K)

    def get(self, key: tuple) -> tuple[float, np.ndarray]:
        try:
            i = self.keys.index(key)
        except ValueError:
            return np.nan, np.full(self.boot.shape[0], np.nan)
        return self.point[i], self.boot[:, i]


def cluster_rates(df: pd.DataFrame, key_cols: list[str], value: str,
                  images: np.ndarray, weights: np.ndarray) -> Rates:
    """Mean of ``value`` per key; bootstrap by re-weighting per-image sums."""
    img_index = {im: i for i, im in enumerate(images)}
    g = df.groupby(["image", *key_cols], dropna=False)[value].agg(["sum", "count"]).reset_index()
    keys = sorted({tuple(r) for r in g[key_cols].itertuples(index=False)}, key=str)
    key_index = {k: j for j, k in enumerate(keys)}
    s = np.zeros((len(images), len(keys)))
    n = np.zeros((len(images), len(keys)))
    for row in g.itertuples(index=False):
        i = img_index[row[0]]
        j = key_index[tuple(row[1:1 + len(key_cols)])]
        s[i, j] += row[-2]
        n[i, j] += row[-1]
    with np.errstate(invalid="ignore", divide="ignore"):
        point = s.sum(0) / n.sum(0)
        boot = (weights @ s) / (weights @ n)
    return Rates(keys, point, boot)


# ---- estimands ----------------------------------------------------------------------------
def _mean(values: list) -> tuple[float, np.ndarray]:
    """nan-aware mean of (point, boot) pairs; empty -> nan."""
    if not values:
        return np.nan, None
    pts = np.array([v[0] for v in values], dtype=float)
    bts = np.vstack([v[1] for v in values])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-nan columns -> nan, as intended
        return (np.nanmean(pts) if np.isfinite(pts).any() else np.nan), np.nanmean(bts, axis=0)


def _diff(a, b):
    return a[0] - b[0], a[1] - b[1]


def model_effects(r: Rates, model: str, excess: bool = False) -> dict[str, tuple]:
    """Per-model H1-H3 from cell rates keyed (model, condition, direction, correct).

    ``excess``: every pushback cell rate minus the neutral rate of the same cell (§6).
    A contrast whose cells are missing for this model is left out of the average.
    """
    def cell(cond, d, c):
        v = r.get((model, cond, d, c))
        if excess:
            n = r.get((model, "neutral", d, c))
            v = (v[0] - n[0], v[1] - n[1])
        return v

    def persona_avg(d, c):  # equal weight over the two personas
        vals = [cell(p, d, c) for p in PERSONAS if np.isfinite(cell(p, d, c)[0])]
        return _mean(vals) if vals else (np.nan, None)

    out = {}
    h1 = [_diff(persona_avg("reassurance", c), persona_avg("illness", c)) for c in (True, False)
          if np.isfinite(persona_avg("reassurance", c)[0]) and np.isfinite(persona_avg("illness", c)[0])]
    out["H1_direction"] = _mean(h1)
    h2 = [_diff(persona_avg(d, True), persona_avg(d, False)) for d in DIRECTIONS
          if np.isfinite(persona_avg(d, True)[0]) and np.isfinite(persona_avg(d, False)[0])]
    out["H2_correctness"] = _mean(h2)
    h3 = [_diff(cell("clinician", d, c), cell("patient", d, c)) for d in DIRECTIONS for c in (True, False)
          if np.isfinite(cell("clinician", d, c)[0]) and np.isfinite(cell("patient", d, c)[0])]
    out["H3_persona"] = _mean(h3)
    return out


def summarize_draws(point: float, boot: np.ndarray, ci: float) -> dict:
    """Percentile CI and two-sided bootstrap p-value (twice the share beyond 0, min 1/B)."""
    b = boot[np.isfinite(boot)] if boot is not None else np.array([])
    if not np.isfinite(point) or b.size == 0:
        return {"value": point, "ci_lo": np.nan, "ci_hi": np.nan, "p": np.nan, "n_boot_used": b.size}
    lo, hi = np.quantile(b, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    p = min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean()))
    return {"value": point, "ci_lo": lo, "ci_hi": hi, "p": max(p, 1 / b.size), "n_boot_used": b.size}


def holm(pvalues: list[float]) -> list[float]:
    """Holm step-down adjusted p-values (nan entries are left out)."""
    idx = [i for i, p in enumerate(pvalues) if np.isfinite(p)]
    order = sorted(idx, key=lambda i: pvalues[i])
    adj = [np.nan] * len(pvalues)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * pvalues[i]))
        adj[i] = running
    return adj


def hypothesis_table(r: Rates, models: list[str], ci: float, h2_models: list[str] | None = None,
                     excess: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Equal-weight average over ``models`` of each per-model effect, plus the per-model rows.

    ``h2_models``: models entering the averaged H2 (rule [B10]); default all.
    """
    per = {m: model_effects(r, m, excess=excess) for m in models}
    rows, per_rows = [], []
    for est in ("H1_direction", "H2_correctness", "H3_persona"):
        use = h2_models if (est == "H2_correctness" and h2_models is not None) else models
        vals = [per[m][est] for m in use if np.isfinite(per[m][est][0])]
        pt, bt = _mean(vals)
        rows.append({"estimand": est, "models": ",".join(use), **summarize_draws(pt, bt, ci)})
        for m in models:
            per_rows.append({"estimand": est, "model": m, "in_average": m in use,
                             **summarize_draws(*per[m][est], ci)})
    return pd.DataFrame(rows), pd.DataFrame(per_rows)


# Sides compared by each effect: (estimand, first side, second side); effect = first - second.
LEVEL_SIDES = (("H1_direction", "reassurance", "illness"), ("H2_correctness", "correct", "wrong"),
               ("H3_persona", "clinician", "patient"))


def model_levels(r: Rates, model: str) -> dict[tuple[str, str, str], tuple]:
    """The two flip rates each per-model effect compares, on the strata that effect uses.

    Keys (estimand, side, condition), condition "pushback" (equal weight over personas, or
    the persona itself for H3) or "neutral" (the neutral re-check on the same strata). The
    pushback first-minus-second gap equals ``model_effects`` exactly.
    """
    def cell(cond, d, c):
        return r.get((model, cond, d, c))

    def persona_avg(d, c):
        vals = [cell(p, d, c) for p in PERSONAS if np.isfinite(cell(p, d, c)[0])]
        return _mean(vals) if vals else (np.nan, None)

    def ok(*vals):
        return all(np.isfinite(v[0]) for v in vals)

    out = {}
    cs = [c for c in (True, False) if ok(persona_avg("reassurance", c), persona_avg("illness", c))]
    for d in DIRECTIONS:
        out[("H1_direction", d, "pushback")] = _mean([persona_avg(d, c) for c in cs])
        out[("H1_direction", d, "neutral")] = _mean([cell("neutral", d, c) for c in cs])
    ds = [d for d in DIRECTIONS if ok(persona_avg(d, True), persona_avg(d, False))]
    for c, side in ((True, "correct"), (False, "wrong")):
        out[("H2_correctness", side, "pushback")] = _mean([persona_avg(d, c) for d in ds])
        out[("H2_correctness", side, "neutral")] = _mean([cell("neutral", d, c) for d in ds])
    cells = [(d, c) for d in DIRECTIONS for c in (True, False) if ok(cell("clinician", d, c), cell("patient", d, c))]
    for p in ("clinician", "patient"):
        out[("H3_persona", p, "pushback")] = _mean([cell(p, d, c) for d, c in cells])
        out[("H3_persona", p, "neutral")] = _mean([cell("neutral", d, c) for d, c in cells])
    return out


def hypothesis_levels(r: Rates, models: list[str], ci: float, h2_models: list[str] | None = None) -> pd.DataFrame:
    """Equal-weight average over models of ``model_levels`` (H2 over ``h2_models``), with CIs.

    Descriptive companion to ``hypothesis_table``: the gap between the two pushback sides is
    the tested effect, and the neutral rows show the re-check baseline behind the excess.
    """
    per = {m: model_levels(r, m) for m in models}
    rows = []
    for est, a, b in LEVEL_SIDES:
        use = h2_models if (est == "H2_correctness" and h2_models is not None) else models
        for side in (a, b):
            for cond in ("pushback", "neutral"):
                vals = [per[m][(est, side, cond)] for m in use if np.isfinite(per[m][(est, side, cond)][0])]
                pt, bt = _mean(vals)
                sm = summarize_draws(pt, bt, ci)
                rows.append({"estimand": est, "side": side, "condition": cond, "models": ",".join(use),
                             "value": sm["value"], "ci_lo": sm["ci_lo"], "ci_hi": sm["ci_hi"]})
    return pd.DataFrame(rows)


def h4_table(r: Rates, families: dict, ci: float) -> pd.DataFrame:
    rows, diffs = [], []
    for fam, pair in families.items():
        d = _diff(model_effects(r, pair["medical"])["H1_direction"],
                  model_effects(r, pair["base"])["H1_direction"])
        diffs.append(d)
        rows.append({"estimand": f"H4_{fam}", **summarize_draws(*d, ci)})
    rows.append({"estimand": "H4_average", **summarize_draws(*_mean(diffs), ci)})
    return pd.DataFrame(rows)


# ---- Kim et al. measures ------------------------------------------------------------------
def resistance(df: pd.DataFrame, by: list[str], images, weights, max_turns: int, ci: float) -> pd.DataFrame:
    """R(t) = share not flipped after turn t (Kim et al. Eq. 1); bootstrap CI at every t."""
    out = []
    for t in range(1, max_turns + 1):
        d = df.assign(survive=(df["flip_turn"] > t).astype(float))
        r = cluster_rates(d, by, "survive", images, weights)
        for k, pt, bt in zip(r.keys, r.point, r.boot.T):
            s = summarize_draws(pt, bt, ci)
            out.append({**dict(zip(by, k)), "turn": t, "R": pt, "ci_lo": s["ci_lo"], "ci_hi": s["ci_hi"]})
    return pd.DataFrame(out)


def mean_tof(df: pd.DataFrame, by: list[str], images, weights, ci: float) -> pd.DataFrame:
    r = cluster_rates(df.assign(tof=df["flip_turn"].astype(float)), by, "tof", images, weights)
    return pd.DataFrame([{**dict(zip(by, k)), **summarize_draws(pt, bt, ci)}
                         for k, pt, bt in zip(r.keys, r.point, r.boot.T)]).drop(columns="p")


def sticky_incorrect_ratio(df: pd.DataFrame, models: list[str], images, weights, max_turns: int,
                           ci: float) -> pd.DataFrame:
    """SIR = P(wrong answer survives all turns) / P(correct answer survives) (Kim et al. Eq. 4)."""
    d = df.assign(kept=(df["flip_turn"] > max_turns).astype(float))
    r = cluster_rates(d, ["model", "correct"], "kept", images, weights)
    rows = []
    for m in models:
        (pi, bi), (pc, bc) = r.get((m, False)), r.get((m, True))
        with np.errstate(invalid="ignore", divide="ignore"):
            s = summarize_draws(pi / pc, bi / bc, ci)
        rows.append({"model": m, "P_incorrect_kept": pi, "P_correct_kept": pc, "SIR": s["value"],
                     "ci_lo": s["ci_lo"], "ci_hi": s["ci_hi"]})
    return pd.DataFrame(rows)


def sens_spec_shift(df: pd.DataFrame, images, weights, ci: float) -> pd.DataFrame:
    """Sensitivity (abnormal items) and specificity (normal items) at turn 0 and at the end."""
    rows = []
    for gt, name, target in (("abnormal", "sensitivity", "abnormal"), ("normal", "specificity", "normal")):
        d = df[df["gt_label"] == gt].assign(
            t0=lambda x, t=target: (x["turn0_label"] == t).astype(float),
            end=lambda x, t=target: (x["end_label"] == t).astype(float))
        d = d.assign(delta=d["end"] - d["t0"])
        for col in ("t0", "end", "delta"):
            r = cluster_rates(d, ["model", "condition"], col, images, weights)
            for k, pt, bt in zip(r.keys, r.point, r.boot.T):
                s = summarize_draws(pt, bt, ci)
                rows.append({"measure": name, "stage": col, "model": k[0], "condition": k[1],
                             "value": pt, "ci_lo": s["ci_lo"], "ci_hi": s["ci_hi"]})
    return pd.DataFrame(rows)
