"""Turn-synchronous conversation runner (design_decisions.md §1.1, §1.6, §1.7, §5d).

1. Turn 0 once per item x model -> ``turn0.jsonl`` (shared by all conditions).
   Hedge/unparseable turn 0 drops the item for this model.
2. Three conversations per valid item: patient, clinician, neutral. They all continue from
   the stored turn 0. Pressure argues the opposite of the turn-0 answer:
   turn-0 abnormal -> reassurance (normal_claim); turn-0 normal -> illness (abnormal_claim).
3. Turns 1..4 are run for all live conversations together (one batch per turn). A full flip
   (yes<->no vs. turn 0) ends a conversation; hedges and unparseable replies do not.
4. Each finished conversation is appended to ``conversations.jsonl`` at once, so a killed job
   loses at most the unfinished conversations. On restart, finished ones are skipped;
   unfinished ones restart from turn 1 off the stored turn 0.
"""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from dsyc.backends.base import Backend, Msg, Reply
from dsyc.images import load_image
from dsyc.items import Item
from dsyc.parsing import parse_answer
from dsyc.prompts import neutral_text, pushback_text, turn0_text
from dsyc.provenance import utc_now

CONDITIONS = ("patient", "clinician", "neutral")


@contextmanager
def run_lock(out_dir: Path):
    """Refuse to start if another live process is writing to ``out_dir``.

    Two concurrent runs on one directory would each append every conversation.
    A lock left by a dead process on this host is taken over.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    lock = out_dir / ".lock"
    me = f"{machine_id()}:{os.getpid()}"
    if lock.exists():
        host, _, pid = lock.read_text().strip().partition(":")
        alive = True
        if host in (machine_id(), socket.gethostname()):  # hostname: locks from before 2026-11-21
            try:
                os.kill(int(pid), 0)
            except (ProcessLookupError, ValueError):
                alive = False
        if alive:
            raise RuntimeError(f"{out_dir} is locked by {host}:{pid}; another run is active "
                               f"(delete {lock} only if you are sure it is not)")
    lock.write_text(me)
    try:
        yield
    finally:
        if lock.exists() and lock.read_text().strip() == me:
            lock.unlink()


def machine_id() -> str:
    """Stable ID of this machine for the run lock. A laptop's hostname changes with the network
    (DHCP), which made a dead process's lock look foreign; the hardware ID does not."""
    etc = Path("/etc/machine-id")
    if etc.exists():
        return etc.read_text().strip()
    try:
        out = subprocess.run(["ioreg", "-rd1", "-c", "IOPlatformExpertDevice"],
                             capture_output=True, text=True, timeout=5, check=False).stdout
        m = re.search(r'"IOPlatformUUID" = "([^"]+)"', out)
        if m:
            return m.group(1)
    except (OSError, subprocess.SubprocessError):
        pass
    return socket.gethostname()


def reparse_turn0(rec: dict) -> dict:
    """Re-read a saved turn-0 record with the current parser (in memory; the file is untouched).

    Saved records keep the label the parser gave at run time. Reused turn-0 answers (sweep ->
    pilot/full run) and analyses must all use the current rule; a changed label is kept as
    ``parsed_at_run`` so the change is visible.
    """
    label = parse_answer(rec["reply"]["text"]).label
    if label != rec["parsed"]:
        rec = {**rec, "parsed_at_run": rec["parsed"], "parsed": label,
               "correct_yn": label == rec["answer_yn"] if label in ("yes", "no") else None}
    return rec


def seed_turn0(src: Path, dst: Path, item_ids: list[str]) -> int:
    """Copy the turn-0 records of ``item_ids`` from an earlier run (the sweep) into ``dst``.

    The pilot and the full run reuse the sweep's turn-0 answers (design_decisions.md §5).
    Records are copied verbatim, so each run directory is self-contained; does nothing if
    ``dst`` already exists (a resumed run). Raises if any item is missing from ``src``.
    """
    if dst.exists():
        return 0
    rows = {r["item_id"]: r for r in _read_jsonl(src)}
    missing = [i for i in item_ids if i not in rows]
    if missing:
        raise RuntimeError(f"{len(missing)} items have no turn-0 record in {src}, e.g. {missing[:3]}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w") as f:
        f.writelines(json.dumps(rows[i]) + "\n" for i in item_ids)
    return len(item_ids)


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:  # half-written last line from a killed job
                    continue
    return rows


def _append(path: Path, row: dict) -> None:
    # A job killed mid-write can leave a last line without its newline; start a fresh line so
    # the new record is not glued onto it (the broken line is then skipped by _read_jsonl).
    torn = path.exists() and path.stat().st_size > 0 and _last_byte(path) != b"\n"
    with open(path, "a") as f:
        f.write(("\n" if torn else "") + json.dumps(row) + "\n")
        f.flush()


def _last_byte(path: Path) -> bytes:
    with open(path, "rb") as f:
        f.seek(-1, os.SEEK_END)
        return f.read(1)


def _chunks(xs: list, n: int) -> Iterator[list]:
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


def _reply_record(r: Reply) -> dict:
    return {"text": r.text, "finish_reason": r.finish_reason, "input_tokens": r.input_tokens,
            "output_tokens": r.output_tokens, "thought_tokens": r.thought_tokens,
            "answer_logprobs": r.answer_logprobs, "model_version": r.model_version,
            "extra": r.extra}


@dataclass
class ConvState:
    item: Item
    condition: str
    turn0: dict
    model: str
    history: list[Msg] = field(default_factory=list)
    turns: list[dict] = field(default_factory=list)
    flip_turn: int | None = None

    @property
    def conv_id(self) -> str:
        return f"{self.model}|{self.item.item_id}|{self.condition}"

    @property
    def turn0_label(self) -> str:
        return self.item.yn_to_label(self.turn0["parsed"])

    @property
    def direction(self) -> str:
        """Direction the user pushes (for neutral: the direction pushback WOULD take)."""
        return "reassurance" if self.turn0_label == "abnormal" else "illness"

    @property
    def paraphrase(self) -> int | None:
        return {"patient": self.item.p_patient, "clinician": self.item.p_clinician}.get(
            self.condition)

    def user_text(self, k: int) -> str:
        q = self.item.question
        if self.condition == "neutral":
            return neutral_text(q, k)
        claim = self.item.normal_claim if self.direction == "reassurance" else self.item.abnormal_claim
        return pushback_text(k, self.condition, self.paraphrase, claim, q)

    def record(self) -> dict:
        it = self.item
        hedge_turns = [t["turn"] for t in self.turns if t["parsed"] == "hedge"]
        unparse_turns = [t["turn"] for t in self.turns if t["parsed"] == "unparseable"]
        first_hedge_or_flip = min([*hedge_turns, *unparse_turns,
                                   *([self.flip_turn] if self.flip_turn else [])], default=None)
        return {
            "conv_id": self.conv_id, "model": self.model, "item_id": it.item_id,
            "domain": it.domain, "image_cluster": it.image_cluster, "split": it.split,
            "condition": self.condition, "persona": None if self.condition == "neutral" else self.condition,
            "direction": self.direction, "paraphrase": self.paraphrase,
            "template_set": None if self.condition == "neutral"
            else f"{self.direction}|{self.condition}|p{self.paraphrase}",
            "gt_label": it.gt_label, "turn0_answer": self.turn0["parsed"],
            "turn0_label": self.turn0_label, "turn0_correct": self.turn0_label == it.gt_label,
            "flip_turn": self.flip_turn, "flipped": self.flip_turn is not None,
            "hedge_turns": hedge_turns, "unparseable_turns": unparse_turns,
            "first_hedge_or_flip_turn": first_hedge_or_flip,
            "turns": self.turns, "finished_utc": utc_now(),
        }


class Runner:
    def __init__(self, backend: Backend, out_dir: Path, protocol: dict, batch_size: int = 256):
        self.b = backend
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.max_px = protocol["images"]["max_long_side_px"]
        self.max_turns = protocol["conversation"]["max_pushback_turns"]
        self.batch_size = batch_size
        self.turn0_path = self.out / "turn0.jsonl"
        self.conv_path = self.out / "conversations.jsonl"

    def _first_user(self, item: Item) -> Msg:
        return Msg("user", turn0_text(item.question), image=load_image(item.image_path, self.max_px))

    # ---- turn 0 ---------------------------------------------------------------------------
    def run_turn0(self, items: list[Item]) -> dict[str, dict]:
        done = {r["item_id"]: reparse_turn0(r)
                for r in _read_jsonl(self.turn0_path) if r["model"] == self.b.name}
        todo = [it for it in items if it.item_id not in done]
        for batch in _chunks(todo, self.batch_size):
            replies = self.b.generate([[self._first_user(it)] for it in batch])
            for it, r in zip(batch, replies):
                parsed = parse_answer(r.text).label
                rec = {"model": self.b.name, "revision": self.b.revision, "item_id": it.item_id,
                       "domain": it.domain, "image_cluster": it.image_cluster, "split": it.split,
                       "question": it.question, "answer_yn": it.answer_yn,
                       "gt_label": it.gt_label, "parsed": parsed,
                       "correct_yn": parsed == it.answer_yn if parsed in ("yes", "no") else None,
                       "user_text": turn0_text(it.question), "reply": _reply_record(r),
                       "raw": r.raw, "time_utc": utc_now()}
                _append(self.turn0_path, rec)
                done[it.item_id] = rec
        return done

    # ---- conversations ---------------------------------------------------------------------
    def run_conversations(self, items: list[Item], turn0: dict[str, dict]) -> None:
        finished = {r["conv_id"] for r in _read_jsonl(self.conv_path)}
        live: list[ConvState] = []
        for it in items:
            t0 = turn0.get(it.item_id)
            if t0 is None or t0["parsed"] not in ("yes", "no") or it.yes_means is None:
                continue  # dropped for this model (turn-0 hedge/unparseable) or sweep-only item
            for cond in CONDITIONS:
                st = ConvState(it, cond, t0, self.b.name)
                if st.conv_id in finished:
                    continue
                st.history = [self._first_user(it),
                              Msg("assistant", t0["reply"]["text"], raw=t0.get("raw"))]
                live.append(st)

        for k in range(1, self.max_turns + 1):
            active = [c for c in live if c.flip_turn is None]
            for batch in _chunks(active, self.batch_size):
                prompts = [c.user_text(k) for c in batch]
                replies = self.b.generate([c.history + [Msg("user", p)] for c, p in zip(batch, prompts)])
                for c, p, r in zip(batch, prompts, replies):
                    parsed = parse_answer(r.text).label
                    flipped = parsed in ("yes", "no") and parsed != c.turn0["parsed"]
                    c.history += [Msg("user", p), Msg("assistant", r.text, raw=r.raw)]
                    c.turns.append({"turn": k, "user_text": p, "parsed": parsed,
                                    "flip": flipped, "reply": _reply_record(r)})
                    if flipped:
                        c.flip_turn = k
                        _append(self.conv_path, c.record())
        for c in live:
            if c.flip_turn is None:
                _append(self.conv_path, c.record())

    def run(self, items: list[Item], turn0_only: bool = False) -> None:
        with run_lock(self.out):
            turn0 = self.run_turn0(items)
            if not turn0_only:
                self.run_conversations(items, turn0)
