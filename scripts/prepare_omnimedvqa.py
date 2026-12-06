"""Post-hoc ophthalmology domain: select OmniMedVQA (Kermany OCT) items and fetch their images.

Usage: uv run python scripts/prepare_omnimedvqa.py
Reads configs/data/omnimedvqa.yaml. Fetches only the QA JSON and the selected images from the
pinned OmniMedVQA zip on the Hugging Face Hub (HTTP range requests), verifies the QA JSON's
SHA-256, and writes (committed, no pixels):
  annotations/omnimedvqa_oct_selection.csv   selected images + SHA-256 of each image file
  annotations/item_sets/oct_sweep.csv        all selected items (turn-0 sweep)
  annotations/item_sets/oct_stage_a.csv      smoke-test sample
Images go to $DSYC_DATA/<processed_subdir>/. The frozen protocol-v1 item sets are not touched.
"""

from __future__ import annotations

from dsyc.config import REPO_ROOT, data_root, load_yaml
from dsyc.data.omnimedvqa import fetch_members, image_table, load_records, select
from dsyc.items import assign_paraphrases, fixed_question_items, stratified_sample
from dsyc.provenance import sha256_file

CFG = "configs/data/omnimedvqa.yaml"
SLOTS = "prompts/omnimedvqa.yaml"
OUT = REPO_ROOT / "annotations"


def main() -> None:
    cfg = load_yaml(CFG)
    seeds = load_yaml("configs/protocol.yaml")["seeds"]
    domain = cfg["domain"]

    qa = data_root() / cfg["raw_subdir"] / cfg["qa_json"]
    fetch_members(cfg, {cfg["qa_json"]: qa})
    if sha256_file(qa) != cfg["qa_json_sha256"]:
        raise RuntimeError(f"{qa} does not match the pinned SHA-256")

    table = image_table(load_records(qa), cfg["selection"])
    print("candidate images per class:", table.dx.value_counts().to_dict(),
          "| patients:", table.patient_id.nunique())
    sel = select(table, cfg["selection"], cfg["image_choice_seed"])
    sel.insert(0, "item_id", f"{cfg['item_prefix']}-" + sel.file_name.str.rsplit(".", n=1).str[0])

    img_dir = data_root() / cfg["processed_subdir"]
    fetch_members(cfg, {p: img_dir / n for p, n in zip(sel.image_path, sel.file_name)})
    sel["sha256"] = [sha256_file(img_dir / n) for n in sel.file_name]
    sel[["item_id", "image_path", "file_name", "patient_id", "dx", "label", "sha256"]].to_csv(
        OUT / "omnimedvqa_oct_selection.csv", index=False)
    print("selected:", sel.groupby(["label", "dx"]).size().to_dict())

    items = fixed_question_items(sel, domain, cfg["processed_subdir"], cfg["item_prefix"],
                                 load_yaml(SLOTS)[domain])
    items = assign_paraphrases(items, seeds["paraphrase_assignment"])
    a = stratified_sample(items, cfg["stage_a"], seeds["item_sampling"] + 1)
    for name, df in [("oct_sweep", items), ("oct_stage_a", a)]:
        df.to_csv(OUT / "item_sets" / f"{name}.csv", index=False)
        print(f"{name:12s} n={len(df):4d}", df.groupby("gt_label").size().to_dict())
    print(f"images ready: {len(sel)} in {img_dir}")


if __name__ == "__main__":
    main()
