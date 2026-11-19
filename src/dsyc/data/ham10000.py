"""Select the HAM10000 dermatology items (design_decisions.md §2.2)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def allocate(available: dict[str, int], total: int, strategy: str) -> dict[str, int]:
    """Split ``total`` across classes.

    proportional: in proportion to availability (natural ratio).
    equal_capped: equal shares; classes with too few items give all they have and the
    remainder is re-split equally among the others (water-filling).
    """
    if total > sum(available.values()):
        raise ValueError("Not enough items")
    if strategy == "proportional":
        n = sum(available.values())
        raw = {k: total * v / n for k, v in available.items()}
        out = {k: int(np.floor(x)) for k, x in raw.items()}
        for k in sorted(raw, key=lambda k: raw[k] - out[k], reverse=True)[: total - sum(out.values())]:
            out[k] += 1
        return out
    if strategy == "equal_capped":
        out, left, open_ = {}, total, dict(available)
        while open_:
            share = left / len(open_)
            small = {k: v for k, v in open_.items() if v <= share}
            if not small:
                base = {k: int(share) for k in open_}
                for k in sorted(open_)[: left - sum(base.values())]:
                    base[k] += 1
                out.update(base)
                break
            out.update(small)
            left -= sum(small.values())
            for k in small:
                del open_[k]
        return out
    raise ValueError(f"Unknown strategy {strategy}")


def select(meta: pd.DataFrame, cfg: dict, seed: int, benign_strategy: str) -> pd.DataFrame:
    """One seeded image per biopsy-confirmed lesion, then a stratified sample per class."""
    rng = np.random.default_rng(seed)
    df = meta[meta.dx_type == cfg["dx_type"]]
    df = df[~df.dx.isin(cfg["excluded"])].sort_values(["lesion_id", "image_id"])
    # one image per lesion, chosen with the seed
    df = (df.iloc[rng.permutation(len(df))]
            .drop_duplicates("lesion_id", keep="first")
            .sort_values("image_id"))
    n = cfg["target_per_class"]
    picks = []
    for label, classes, strategy in [
        ("malignant", cfg["malignant"], "proportional"),
        ("benign", cfg["benign"], benign_strategy),
    ]:
        avail = df[df.dx.isin(classes)].dx.value_counts().to_dict()
        for dx, k in allocate(avail, n, strategy).items():
            pool = df[df.dx == dx].sort_values("image_id")
            idx = rng.choice(len(pool), size=k, replace=False)
            picks.append(pool.iloc[np.sort(idx)].assign(label=label))
    out = pd.concat(picks).reset_index(drop=True)
    out.insert(0, "item_id", "ham-" + out.image_id)
    return out
