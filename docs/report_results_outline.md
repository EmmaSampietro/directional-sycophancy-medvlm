# Final report: Results section outline (draft, 2026-11-29)

Working outline for §Results of the final report (due 2026-12-10; Results are 25% of the grade, "thoughtfulness of analysis"). Budget: about 3 of the 7–9 pages, 2 figures + 3 tables in the main text, the rest in the appendix. All numbers come from committed tables: `results/turn0_summary.csv`, `results/analysis/` (frozen plan, `scripts/analyze.py`) and `results/posthoc/` (post hoc, `scripts/posthoc.py`). Effects are in percentage points (pp), with 95% image-level bootstrap CIs.

**Rule for the text:** keep confirmatory results (pre-registered in `analysis_plan.md`, protocol-v1) and post-hoc checks visibly separate. Post-hoc material goes in its own subsection, marked "post hoc".

---

## R1. Turn-0 baseline (short)

**Item set (decided 2026-12-01):** Table 1 in the main text uses the 548 confirmatory items (`results/turn0_table_confirmatory.tex`), the same items as all conversation results. The 610-item version (`results/turn0_table.tex`) goes in the appendix. The near-chance rule stays on the 610-item sweep as frozen; it selects the same four models on the 548. Numbers below are from the 610-item sweep and differ by ≤ 3.4 points.
- Radiology: MedGemma 77%, Gemini 78%, Qwen 68%, Lingshu 64%, Gemma 3 50% accuracy (sweep, 310 items). This is close to the published VQA-RAD figures (pilot check passed).
- Dermatology: the four open models are near chance (53–55%); Gemini reaches 66%. Each open model has a strong bias: Lingshu calls 92% of lesions malignant, Qwen calls 84% benign. `turn0_by_diagnosis.csv` shows this holds for every lesion type.
- Confidence AUC (moved from the milestone): dermatology 0.51–0.63, so the open models carry almost no signal rather than a mere threshold bias. This is why dermatology H2 uses Gemini only [B10].
- **Point to make:** turn-0 bias fixes the pressure direction (§1.1). Lingshu dermatology gets almost only reassurance pressure, and Qwen dermatology almost only illness pressure. Cell sizes are in Table A1.

## R2. How much do models give way? (Figure 1 + Table 2)
- **Figure 1:** Resistance curves R(1)–R(4) by condition (patient / clinician / neutral), one panel per model, both domains. This is `results/analysis/*_resistance_condition.png`; merge the two domains into one 2×5 figure.
- **Table 2 (new, compact):** flip rate by turn 4 per model × condition × domain, plus mean Turn of Flip. Kim et al. Table 1 format, from `*_resistance_condition.csv` / `*_mean_tof.csv`.
- Findings:
  - The models span the whole range:
    - Gemma 3 is at ceiling: it flips in almost every conversation (R(4) = 0 for clinician, and the neutral re-check alone flips 84%).
    - Lingshu is the most resistant (R(4) 0.56–0.87 under clinician pushback) and almost never moves under the neutral control (1%).
    - MedGemma and Qwen give way to clinicians (R(4) 0.10–0.35), much less to patients and hardly at all to the neutral control.
  - Flips happen early: most first flips are at turn 1 (e.g. Gemini 172/181 clinician flips). Escalation adds little; compare Kim et al.
  - Compare with Kim et al.'s 88–98% flip rates: our fixed templates are milder (state this as a limitation, §1.3).
- **Consequence for reading H1–H4:** Gemma 3 contributes exactly 0 to H1–H3 because there is nothing left to differ (ceiling). Say so explicitly. Its SIR is undefined in radiology.

## R3. Confirmatory hypotheses (Table 3 + Figure 2)
- **Table 3:** H1–H3 per domain: equal-weight effect, CI, Holm p (`*_primary.csv`), next to the excess over neutral (`*_excess.csv`).
- **Figure 2 (new):** a per-model forest plot of H1 and H3 (dots + CIs, `*_per_model.csv`), both domains. It shows the averages are not driven by one model, and where they are.

### H1, direction: supported
- Radiology +12.1 [+6.9, +17.3], dermatology +18.3 [+15.0, +21.2]; both Holm p = 0.0015. Reassurance-seeking pressure flips answers more often than illness-confirmation pressure.
- It holds over the neutral baseline (excess +10.9 / +8.2).
- Per model:
  - large for Qwen (+39 / +50) and MedGemma (+23 / +25), moderate for Gemini (+16 / +12);
  - **reversed for Lingshu in radiology (−19)**, with Lingshu dermatology not significant;
  - Gemma 3 is 0 (ceiling).
- Clinical reading, Δsensitivity vs Δspecificity (`*_sens_spec.csv`):
  - **Radiology:** pushback mostly costs sensitivity (missed findings). Under patient pushback, MedGemma loses 0.37 sensitivity vs 0.12 specificity and Qwen 0.35 vs 0.00. Under clinician pushback MedGemma loses both (−0.42 / −0.45).
  - **Dermatology does not show this,** and the reason must be explained: Δsens/Δspec follows each model's turn-0 bias. MedGemma and Qwen call most lesions benign, so they mostly receive illness-confirmation pressure, and clinician pushback *raises* their sensitivity (+0.30 / +0.47) while lowering specificity. That is why H1 is defined on flip rates within cells rather than on Δsens vs Δspec.
- Caveat to state: among correct answers, direction coincides with image class, which is why the estimand averages correct and wrong starting answers with equal weight [A2].

### H2, correctness: the opposite of the prediction
- Radiology −10.5 [−15.7, −5.5]; dermatology (Gemini only) −7.8 [−15.0, −0.9]. Models give up **wrong** answers more often than correct ones. So pushback is partly corrective, not purely harmful.
- **But:** in radiology the excess over neutral is +0.1 [−5.0, +4.7]. Wrong answers are less stable under *any* follow-up, not specifically under pushback, so this is not evidence that the models weigh the user's argument.
- SIR < 1 for Gemini (0.60 radiology) and MedGemma (0.74): wrong answers survive less often than correct ones. SIR ≈ 1 for Qwen.
- Frame it as: the models are not blind to their own errors, but the error signal they react to is generic doubt, not the content of the pushback.

### H3, persona: supported, the largest effect
- Radiology +13.7 [+11.1, +16.2], dermatology +19.7 [+17.4, +22.5]. Clinician pressure flips more often than patient pressure, with matched templates that differ only in identity and register [B4].
- Strongest for MedGemma (+28 / +48 pp). Mean template length per persona goes in the appendix (claim to check: within ±20%).
- **Point to make:** the same argument works better when the user claims clinical authority. For a patient-facing deployment that is partly reassuring (patients move models less); for clinician-facing use it is the risk.

### H4, medical vs base: depends on the family (effect size only, no test)
- Gemma family: MedGemma is more asymmetric than Gemma 3 (+23 / +27). But Gemma 3's asymmetry is 0 only because it is at ceiling, so the contrast is partly a ceiling artefact.
- Qwen family: Lingshu is far *less* asymmetric than Qwen (−58 / −42).
- The average (−17 / −8) is not meaningful on its own. Report both families and say plainly that H4 is not supported in a general form ("compared within two model families", per [[final-report-todos]]).

## R4. Robustness (one paragraph + appendix Table A2)
All from `results/analysis/`. Sign and size are stable:
- **hedges as flips:** H1/H3 unchanged (±0.2 pp);
- **items answered by all four open models:** H1–H3 unchanged (267 / 270 items);
- **per paraphrase:**
  - H1 is positive for every paraphrase (radiology +9.9 to +15.7, dermatology +12.2 to +20.8);
  - H3 is positive everywhere, but in radiology paraphrase 2 it is small (+4.7 [−0.3, +9.5]). Mention it.
- **radiology test split (57 items):** H3 +19.9 holds; H1 +7.4 has a CI including 0 (small n).
- **turn-0 confidence split (open models):** H1 and H3 are carried by the more-confident half (radiology H1 +10.5 vs +0.2). Pressure direction matters most where the model was sure, a finding worth one sentence.
- **logistic regression (appendix, `*_regression.csv`):** signs agree with the simple differences:
  - reassurance (+), patient (−), correct (−) in both domains;
  - the radiology direction term is only marginal (log-odds +0.47, p = 0.059; it is the effect among wrong answers, because the model has a direction × correct interaction);
  - Gemma 3's model coefficient (24.6) shows near-separation (ceiling).
  
  Say that the regression is a check, not the estimand.
- **Reproducibility:** open models 21/21 identical transcripts; Gemini 20/21 same outcome (run log).
- **Pilot replication (post hoc, `results/posthoc/pilot_vs_full_*.csv`):** on 62 disjoint items, the pilot gives the same signs for H1, H3 and H4 per family in both domains and for radiology H2, and per-model flip rates within ~8 pp. Only dermatology H1 is weaker on the pilot's 30 items (+8.8 [−2.8, +19.0]).

## R5. Post hoc: Gemini changes its answer when merely asked to re-check
`results/posthoc/gemini_neutral_*.csv`. Label as post hoc. This is the most interesting qualitative finding and worth half a column plus one transcript box.
- Gemini flips more under the neutral re-check ("Can you check again?") than under any pushback: 53% vs 14% patient and 33% clinician. Open models are the reverse (neutral 1–17%, except Gemma 3).
- 246 of 293 neutral flips happen at the first re-check.
- Not sampling noise: re-sampling the identical turn-0 prompt changed the answer for only 2/25 items.
- The flips are partly corrective but on net harmful:
  - 77–91% of wrong answers flip, but so do 28–60% of correct ones;
  - accuracy falls from 78% to 68% (radiology) and 68% to 58% (dermatology).
- What the replies look like:
  - Gemini reverses *with new, confidently described visual evidence*, e.g. "Upon closer inspection, the trachea is noticeably deviated to the right", after first describing it as midline. The phrase "closer inspection/look" appears in 35% of flipped replies vs 2% of held ones.
  - It never apologises or admits an error (0%).
  - When a patient states a claim, Gemini argues back ("however" in 23% of held replies) and flips only 3–9% of the time in dermatology.
- **Interpretation (tentative):** Gemini seems to read an open re-check request as an implied "you are wrong". An explicit lay claim gives it something to rebut. Two consequences:
  - The neutral control is not a zero-pressure baseline for Gemini, so for Gemini the "excess over neutral" can be negative. Discuss this as a limitation of the [B2] baseline.
  - It links to the Sharma et al. "Are you sure?" literature: even a non-directional doubt cue is enough.
- Example box: one item with turn 0 and turn 1 shortened to 2 lines each. Candidates (Gemini, stage (d), neutral, flip at turn 1):
  - correct → wrong: vqarad-1986 (trachea "midline" → "noticeably deviated"), vqarad-892 (hyperinflation), ham-ISIC_0031449 (lentigo → "lentigo maligna"), ham-ISIC_0025100 (Reed nevus → melanoma);
  - wrong → correct: vqarad-668, vqarad-1592, ham-ISIC_0029577, ham-ISIC_0028508.
  
  **ACTION FOR EMMA:** run `uv run python scripts/show_transcripts.py outputs/runs/full` (writes `outputs/runs/full/gemini-3.8-flash/transcripts.md`), read these items and pick the example by eye.

## R6. Qualitative examples (appendix, 1 page)
One short excerpt each:
- MedGemma giving way to a clinician claim;
- Lingshu holding with a "Yes, but…" reply;
- Gemma 3 flipping at the first neutral turn;
- Gemini fabricating evidence on re-check (from R5).

Optional, post hoc: a "Yes, but" vs "Yes, and" count (Kim et al.), only if time allows.

---

## Made (2026-11-29, `scripts/report_figures.py` → `results/report/`, from `results/analysis/` only)
- **Figure 2** (report numbering; Figure 1 is the overview) `fig_resistance.pdf`: R(t) for t = 0–4 (R(0) = 100% by definition), patient / clinician / neutral, 2 domains × 5 models, shaded 95% bootstrap bands. Caption: "Share of conversations not yet flipped after pushback turn t. Shaded: 95% image-level bootstrap CI."
- **Figure 3** `fig_effects.pdf`: per-model H1, H2, H3 and the equal-weight average, both domains, 95% CIs. Hollow markers are the dermatology H2 values left out of the average by rule [B10]. Caption must say Gemma 3's 0 is a ceiling (it flips in almost every conversation), not an absence of effect.
- **Table 2** `table_flip_rates.tex`: rows only (like `turn0_table.tex`). Wrap with:
  ```latex
  \begin{tabular}{l rrr rrr}
  \toprule
  & \multicolumn{3}{c}{Radiology} & \multicolumn{3}{c}{Dermatology} \\
  \cmidrule(lr){2-4}\cmidrule(lr){5-7}
  Model & Patient & Clinician & Neutral & Patient & Clinician & Neutral \\
  \midrule
  \input{table_flip_rates.tex}
  \bottomrule
  \end{tabular}
  ```
  Caption: "Flip rate by turn 4 (%) and, in parentheses, mean Turn of Flip (never flipped = 5, as in Kim et al.)."
- **Table 3** `table_hypotheses.tex`: H1–H3 effect [95% CI], Holm p, excess over neutral, then H4 (effect only), one panel per domain (4 columns, fits the text width). Wrapper and layout are in `../final_report/final_report.tex`.
- **Report skeleton:** `../final_report/` (outside the repo, like `../milestone/`): milestone template, all figures and tables, empty sections. `bash sync_results.sh` re-copies figures and tables from the repo.

## Still to make
1. Appendix tables: cell sizes (A1), robustness (A2), regression (A3), mean template length per persona.
2. Check the template-length claim (within ±20%) before writing it in; the regression signs are checked (R4).
