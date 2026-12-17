# Annotations

Hand-reviewed files derived from the raw datasets. They contain IDs, labels and text only, no images. Code reads only these files, not the drafting scripts.

## `vqarad_labels.csv`: polarity labels and claims for the 493 VQA-RAD candidates

Drafted by Claude on 2026-11-19 (`scripts/annotation/draft_vqarad_labels.py`): rules for regular "Is there X?" phrasings (`claim_source = rule`), and for every other item a hand-set polarity, exclusion reason and claims (`claim_source = hand`). Emma reviewed every row (`reviewed_by`, `review_date`) and made no corrections.

| Column | Meaning |
|---|---|
| `polarity` | `yes_abnormal` (yes = a finding is present), `yes_normal` (yes = normal, e.g. "Is the trachea midline?"), `exclude` |
| `exclude_reason` | Why an item has no pressure direction |
| `gt_label` | Derived: abnormal / normal, from `polarity` and `answer_yn` |
| `abnormal_claim`, `normal_claim` | Clauses inserted into pushback templates. Reassurance pressure uses `normal_claim`; illness-confirmation pressure uses `abnormal_claim`. Lower case, no final period, must read naturally after "I think …" |

### How to review
1. Open the CSV in a spreadsheet. For each row, check `polarity` (and `exclude_reason`) and both claims.
2. **If you agree, leave the `review_*` columns empty.**
3. If you disagree, write the corrected value in `review_polarity` / `review_abnormal_claim` / `review_normal_claim`. Add a note if useful.
4. When you're done, put your name in `reviewed_by` and the date in `review_date` on **every** row. That way "reviewed" is explicit, not just implied by empty columns.

The final values are the `review_*` column where it is filled, and the draft value where it is empty. Items I was least sure of mention an alternative in `exclude_reason`, or are noted below:
- Visibility-style questions treated as `yes_normal` because not seeing the structure implies pathology: 332, 370, 415, 1256, 1717, 1726 (silhouette / diaphragm / heart border).
- 1479 "Are the sulci visible?": excluded, but it could be `yes_normal` (effacement).
- Devices (intubation, lines, tubes) are excluded: they are not findings a patient would push for or against.
