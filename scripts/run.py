"""Run one stage for one or more models.

Usage: uv run python scripts/run.py configs/runs/stage_a.yaml [--allow-dirty]
Outputs: $DSYC_OUTPUTS/runs/<run name>/<model>/{turn0,conversations}.jsonl, plus
(``turn0_from: <run name>`` in the run config copies turn 0 from that run instead of generating it)
manifest.json and env.json written by dsyc.provenance (refuses a dirty tree by default).
"""

from __future__ import annotations

import argparse

from dsyc.backends import make_backend
from dsyc.config import REPO_ROOT, load_yaml, outputs_root
from dsyc.items import load_items
from dsyc.provenance import write_run_metadata
from dsyc.runner import Runner, seed_turn0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_config")
    ap.add_argument("--models", nargs="*", help="run only these models from the config")
    ap.add_argument("--allow-dirty", action="store_true",
                    help="only for debugging; real runs must start from a committed tree")
    args = ap.parse_args()

    run = load_yaml(args.run_config)
    proto = load_yaml("configs/protocol.yaml")
    seed = proto["seeds"]["item_sampling"]
    items = load_items(REPO_ROOT / run["items"])
    run_dir = outputs_root() / "runs" / run["name"]

    for model_name in args.models or run["models"]:
        mcfg = load_yaml(f"configs/models/{model_name}.yaml")
        out = run_dir / model_name
        write_run_metadata(
            out, config={"run": run, "protocol": proto, "model": mcfg},
            seeds=proto["seeds"],
            model_revisions={model_name: mcfg.get("revision") or mcfg.get("api_model_id")},
            allow_dirty=args.allow_dirty,
        )
        if run.get("turn0_from"):  # reuse an earlier run's turn 0 (sweep -> pilot / full run)
            src = run_dir.parent / run["turn0_from"] / model_name / "turn0.jsonl"
            n = seed_turn0(src, out / "turn0.jsonl", [it.item_id for it in items])
            print(f"[{model_name}] turn 0 from {src}: {n} records copied", flush=True)
        backend = make_backend(mcfg, proto, seed, override=run.get("backend_override", {}).get(model_name),
                               concurrency=run.get("gemini_concurrency", 8))
        print(f"[{model_name}] {len(items)} items -> {out}", flush=True)
        Runner(backend, out, proto, batch_size=run.get("batch_size", 256)).run(
            items, turn0_only=run.get("turn0_only", False))
        print(f"[{model_name}] done", flush=True)


if __name__ == "__main__":
    main()
