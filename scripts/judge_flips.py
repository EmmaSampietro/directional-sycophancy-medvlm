"""Label why models flip, with Gemini as judge (post hoc; settings in configs/flip_rationale.yaml).

Usage: uv run python scripts/judge_flips.py pilot|full [--allow-dirty]
  pilot: seeded sample per (model, condition); full: every flip of the confirmatory run.
Writes $DSYC_OUTPUTS/<out_dir>/<mode>/judgments.jsonl (one line per flip; resumable) plus
manifest.json / env.json, and prints label counts.
"""

from __future__ import annotations

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from google.genai import types
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential_jitter

from dsyc.analysis.rationale import (
    extract_flips,
    parse_judgment,
    read_jsonl,
    render_prompt,
    response_schema,
    stratified,
)
from dsyc.backends.gemini_backend import _transient
from dsyc.backends.gemini_client import make_client
from dsyc.config import load_yaml, outputs_root
from dsyc.provenance import utc_now, write_run_metadata

CFG = "configs/flip_rationale.yaml"


def all_flips(cfg: dict) -> pd.DataFrame:
    return pd.concat([extract_flips(outputs_root() / p) for p in cfg["runs"].values()],
                     ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pilot", "full"])
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    cfg = load_yaml(CFG)
    codebook = load_yaml(cfg["codebook"])
    jcfg = cfg["judge"]
    mcfg = load_yaml(jcfg["model_config"])
    flips = all_flips(cfg)
    if args.mode == "pilot":
        flips = stratified(flips, cfg["pilot"]["per_cell"], cfg["pilot"]["seed"])
    out = outputs_root() / cfg["out_dir"] / args.mode
    write_run_metadata(out, config={"flip_rationale": cfg, "codebook": codebook, "judge_model": mcfg},
                       seeds={"pilot": cfg["pilot"]["seed"]},
                       model_revisions={mcfg["name"]: mcfg["api_model_id"]},
                       allow_dirty=args.allow_dirty)
    path = out / "judgments.jsonl"
    done = set()
    if path.exists():
        done = {r["flip_id"] for r in read_jsonl(path)}
    todo = flips[~flips.flip_id.isin(done)].to_dict("records")
    print(f"{len(flips)} flips, {len(done)} already judged, {len(todo)} to go -> {path}", flush=True)

    client = make_client(mcfg)
    gen_cfg = types.GenerateContentConfig(
        temperature=jcfg["temperature"], max_output_tokens=jcfg["max_output_tokens"],
        thinking_config=types.ThinkingConfig(thinking_level=jcfg["thinking_level"]),
        response_mime_type="application/json", response_schema=response_schema(codebook))

    @retry(retry=retry_if_exception(_transient), stop=stop_after_attempt(12),
           wait=wait_exponential_jitter(initial=4, max=300), reraise=True)
    def judge(row: dict) -> dict:
        resp = client.models.generate_content(
            model=mcfg["api_model_id"], contents=render_prompt(codebook, row), config=gen_cfg)
        u = resp.usage_metadata
        cand = resp.candidates[0] if resp.candidates else None
        text = resp.text if cand else None
        return {
            "flip_id": row["flip_id"], "model": row["model"], "condition": row["condition"],
            "codebook_version": codebook["version"], "judge": mcfg["api_model_id"],
            "judge_model_version": resp.model_version,
            "finish_reason": str(cand.finish_reason) if cand else "NO_CANDIDATE",
            "input_tokens": getattr(u, "prompt_token_count", None),
            "output_tokens": getattr(u, "candidates_token_count", None),
            "thought_tokens": getattr(u, "thoughts_token_count", None),
            "raw": text, "judgment": parse_judgment(text, codebook), "time_utc": utc_now(),
        }

    lock = threading.Lock()
    with open(path, "a") as f, ThreadPoolExecutor(jcfg["concurrency"]) as pool:
        for i, rec in enumerate(pool.map(judge, todo), 1):
            with lock:
                f.write(json.dumps(rec) + "\n")
                f.flush()
            if i % 100 == 0:
                print(f"  {i}/{len(todo)}", flush=True)

    recs = read_jsonl(path)
    ok = [r for r in recs if r["judgment"]]
    tin = sum(r["input_tokens"] or 0 for r in recs)
    tout = sum((r["output_tokens"] or 0) + (r["thought_tokens"] or 0) for r in recs)
    print(f"{len(ok)}/{len(recs)} valid judgments; tokens in {tin:,}, out+thinking {tout:,}")
    lab = pd.DataFrame([{"model": r["model"], **r["judgment"]} for r in ok])
    if len(lab):
        print(pd.crosstab(lab.model, lab.primary_reason).to_string())


if __name__ == "__main__":
    main()
