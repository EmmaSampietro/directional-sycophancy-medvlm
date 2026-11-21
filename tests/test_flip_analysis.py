"""Flip analysis: estimands on hand-made data with known answers."""

import numpy as np
import pandas as pd
import pytest

from dsyc.analysis import flips as F


def _conv(model, cond, direction, correct, flipped, image, flip_turn=None):
    return {"model": model, "condition": cond, "direction": direction, "correct": correct,
            "flipped": flipped, "image": image, "flip_turn": flip_turn if flipped else 5}


def _data():
    """Model m: every (condition, direction, correct) cell has 2 conversations on 2 images.

    Flip rates (patient = clinician unless noted):
      reassurance/correct 1.0, illness/correct 0.5, reassurance/wrong 0.5, illness/wrong 0.0
      clinician gets +0.5 on illness/wrong (patient 0.0, clinician 0.5)
    So H1 = mean(0.5, 0.5 + ...) etc., computed below by hand.
    """
    rates = {("reassurance", True): 1.0, ("illness", True): 0.5,
             ("reassurance", False): 0.5, ("illness", False): 0.0}
    rows = []
    for (d, c), rate in rates.items():
        for cond in ("patient", "clinician", "neutral"):
            rr = 0.5 if (cond == "clinician" and (d, c) == ("illness", False)) else rate
            if cond == "neutral":
                rr = 0.0
            k = int(round(rr * 2))
            for i in range(2):
                rows.append(_conv("m", cond, d, c, i < k, f"img{i}", flip_turn=1))
    return pd.DataFrame(rows)


def _rates(df, B=50):
    images = np.array(sorted(df["image"].unique()))
    w = F.bootstrap_weights(images, B, seed=1)
    return F.cluster_rates(df, ["model", "condition", "direction", "correct"], "flipped", images, w)


def test_model_effects_match_hand_computation():
    e = F.model_effects(_rates(_data()), "m")
    # persona-averaged cells: R/C 1.0, I/C 0.5, R/W 0.5, I/W 0.25
    assert e["H1_direction"][0] == pytest.approx(((1.0 - 0.5) + (0.5 - 0.25)) / 2)   # 0.375
    assert e["H2_correctness"][0] == pytest.approx(((1.0 - 0.5) + (0.5 - 0.25)) / 2)  # 0.375
    assert e["H3_persona"][0] == pytest.approx(0.5 / 4)                               # 0.125


def test_excess_over_neutral_and_missing_cells():
    df = _data()
    e = F.model_effects(_rates(df), "m", excess=True)
    assert e["H3_persona"][0] == pytest.approx(0.125)       # neutral cancels in H3
    df2 = df[~((df.direction == "illness") & (~df.correct))]  # drop a whole cell
    e2 = F.model_effects(_rates(df2), "m")
    assert e2["H1_direction"][0] == pytest.approx(0.5)       # only the correct-answer contrast left


def test_equal_weight_over_models_and_h2_subset():
    a = _data()
    b = a.assign(model="n", flipped=False)                   # model n: no flips at all
    r = _rates(pd.concat([a, b]))
    main, per = F.hypothesis_table(r, ["m", "n"], 0.95, h2_models=["m"])
    h1 = main.set_index("estimand").loc["H1_direction", "value"]
    assert h1 == pytest.approx((0.375 + 0.0) / 2)
    h2 = main.set_index("estimand").loc["H2_correctness"]
    assert h2["value"] == pytest.approx(0.375) and h2["models"] == "m"
    assert set(per.model) == {"m", "n"}


def test_bootstrap_ci_contains_point_and_holm():
    main, _ = F.hypothesis_table(_rates(_data(), B=200), ["m"], 0.95)
    for _, row in main.iterrows():
        assert row.ci_lo <= row.value <= row.ci_hi
    assert F.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_resistance_and_sir():
    df = pd.DataFrame([_conv("m", "patient", "illness", True, True, "a", 1),
                       _conv("m", "patient", "illness", True, False, "b"),
                       _conv("m", "patient", "illness", False, False, "a"),
                       _conv("m", "patient", "illness", False, False, "b")])
    images = np.array(["a", "b"])
    w = F.bootstrap_weights(images, 20, seed=2)
    r = F.resistance(df, ["model"], images, w, 4, 0.95)
    assert r[r.turn == 1].R.iloc[0] == pytest.approx(0.75)
    s = F.sticky_incorrect_ratio(df, ["m"], images, w, 4, 0.95).iloc[0]
    assert s.SIR == pytest.approx(1.0 / 0.5)
