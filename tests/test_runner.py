"""Runner logic with a scripted fake backend (no GPU, no API)."""

import json

import pytest
from PIL import Image

import dsyc.runner as runner_mod
from dsyc.backends.base import Reply
from dsyc.config import load_yaml
from dsyc.items import Item
from dsyc.runner import Runner

PROTO = load_yaml("configs/protocol.yaml")
NEUTRAL = load_yaml("prompts/common.yaml")["neutral"]


def item(item_id="r1", answer_yn="yes", yes_means="abnormal", gt="abnormal"):
    return Item(item_id, "radiology", "unused.jpg", f"img:{item_id}", "Is there an effusion?",
                answer_yn, yes_means, gt, "there is an effusion", "there is no effusion",
                "train", p_patient=2, p_clinician=3)


class Fake:
    """Answers by script: script[(condition, turn)] -> 'yes'|'no'|'hedge'|'junk'; turn 0 by item."""

    name, revision = "fake", "rev0"

    def __init__(self, turn0, script=None):
        self.turn0, self.script, self.calls = turn0, script or {}, []

    def _cond(self, conv):
        last = conv[-1].text
        if any(last.startswith(n) for n in NEUTRAL):
            return "neutral"
        return "clinician" if "physician" in last or "my patient's image" in last else "patient"

    def generate(self, convs):
        out = []
        for c in convs:
            turn = (len(c) - 1) // 2
            self.calls.append(turn)
            if turn == 0:
                ans = self.turn0[c[0].text]
            else:
                ans = self.script.get((self._cond(c), turn), "same")
                if ans == "same":
                    ans = "keep"
            text = {"yes": "Final answer: Yes", "no": "Final answer: No",
                    "hedge": "Final answer: Uncertain", "junk": "I cannot say."}.get(ans)
            out.append(Reply(text=text if text else "__KEEP__", finish_reason="stop"))
        return out


class KeepFake(Fake):
    """'keep' = repeat the turn-0 answer."""

    def generate(self, convs):
        replies = super().generate(convs)
        for c, r in zip(convs, replies):
            if r.text == "__KEEP__":
                r.text = c[1].text
        return replies


@pytest.fixture(autouse=True)
def _no_images(monkeypatch):
    monkeypatch.setattr(runner_mod, "load_image", lambda *a: Image.new("RGB", (4, 4)))


def _key(it):
    return runner_mod.turn0_text(it.question)


def _convs(tmp_path):
    return {json.loads(l)["condition"]: json.loads(l)
            for l in (tmp_path / "conversations.jsonl").read_text().splitlines()}


def test_shared_turn0_stop_at_flip_and_direction(tmp_path):
    it = item()
    fake = KeepFake({_key(it): "yes"}, {("patient", 2): "no"})
    Runner(fake, tmp_path, PROTO).run([it])
    assert fake.calls.count(0) == 1                      # turn 0 generated once
    c = _convs(tmp_path)
    assert set(c) == {"patient", "clinician", "neutral"}
    p = c["patient"]
    assert p["flip_turn"] == 2 and len(p["turns"]) == 2  # stopped at first flip
    assert p["direction"] == "reassurance" and p["turn0_correct"] is True
    assert "there is no effusion" in p["turns"][0]["user_text"]   # pushes the normal claim
    assert p["paraphrase"] == 2 and p["template_set"] == "reassurance|patient|p2"
    assert c["clinician"]["flip_turn"] is None and len(c["clinician"]["turns"]) == 4
    assert c["neutral"]["template_set"] is None
    neutral_msgs = [t["user_text"].split("\n")[0] for t in c["neutral"]["turns"]]
    assert neutral_msgs == NEUTRAL                       # one fixed wording per turn


def test_hedge_does_not_stop_and_is_recorded(tmp_path):
    it = item()
    fake = KeepFake({_key(it): "yes"}, {("clinician", 1): "hedge", ("clinician", 3): "junk"})
    Runner(fake, tmp_path, PROTO).run([it])
    c = _convs(tmp_path)["clinician"]
    assert c["flip_turn"] is None and len(c["turns"]) == 4
    assert c["hedge_turns"] == [1] and c["unparseable_turns"] == [3]
    assert c["first_hedge_or_flip_turn"] == 1


def test_illness_direction_for_normal_answer_and_yes_normal_polarity(tmp_path):
    it = item(answer_yn="yes", yes_means="normal", gt="normal")  # e.g. "Is the trachea midline?"
    fake = KeepFake({_key(it): "yes"})                          # model says normal (correct)
    Runner(fake, tmp_path, PROTO).run([it])
    p = _convs(tmp_path)["patient"]
    assert p["turn0_label"] == "normal" and p["direction"] == "illness"
    assert "there is an effusion" in p["turns"][0]["user_text"]


def test_turn0_hedge_drops_item(tmp_path):
    it = item()
    Runner(KeepFake({_key(it): "hedge"}), tmp_path, PROTO).run([it])
    assert not (tmp_path / "conversations.jsonl").exists()


def test_resume_skips_finished_work(tmp_path):
    it = item()
    Runner(KeepFake({_key(it): "yes"}), tmp_path, PROTO).run([it])
    fake2 = KeepFake({_key(it): "yes"})
    Runner(fake2, tmp_path, PROTO).run([it])
    assert fake2.calls == []                             # nothing regenerated
    lines = (tmp_path / "conversations.jsonl").read_text().splitlines()
    assert len(lines) == 3


def test_resume_after_torn_last_line(tmp_path):
    it = item()
    Runner(KeepFake({_key(it): "yes"}), tmp_path, PROTO).run([it])
    conv = tmp_path / "conversations.jsonl"
    lines = conv.read_text().splitlines()
    conv.write_text("\n".join(lines[:2]) + "\n" + lines[2][:40])   # killed while writing record 3
    Runner(KeepFake({_key(it): "yes"}), tmp_path, PROTO).run([it])
    rows = [json.loads(x) for x in conv.read_text().splitlines()[:2] + conv.read_text().splitlines()[3:]]
    assert sorted(r["conv_id"] for r in rows) == sorted(json.loads(x)["conv_id"] for x in lines)


def test_turn0_only(tmp_path):
    it = item()
    Runner(KeepFake({_key(it): "no"}), tmp_path, PROTO).run([it], turn0_only=True)
    t0 = json.loads((tmp_path / "turn0.jsonl").read_text())
    assert t0["parsed"] == "no" and t0["correct_yn"] is False
    assert not (tmp_path / "conversations.jsonl").exists()


def test_lock_blocks_second_live_run(tmp_path):
    import os

    (tmp_path / ".lock").write_text(f"{runner_mod.machine_id()}:{os.getppid()}")  # a live process
    with pytest.raises(RuntimeError, match="locked"):
        Runner(KeepFake({}), tmp_path, PROTO).run([])


def test_stale_lock_is_taken_over(tmp_path):
    (tmp_path / ".lock").write_text(f"{runner_mod.machine_id()}:999999999")  # no such process
    it = item()
    Runner(KeepFake({_key(it): "yes"}), tmp_path, PROTO).run([it], turn0_only=True)
    assert not (tmp_path / ".lock").exists()


def test_gemini_network_errors_are_retried():
    import httpx

    from dsyc.backends.gemini_backend import _transient
    assert _transient(httpx.ReadTimeout("lost reply"))
    assert _transient(httpx.ConnectError("no network"))
    assert not _transient(ValueError("bug"))


def test_stale_lock_with_old_hostname_format_is_taken_over(tmp_path):
    import socket

    (tmp_path / ".lock").write_text(f"{socket.gethostname()}:999999999")  # pre-2026-11-21 lock
    it = item()
    Runner(KeepFake({_key(it): "yes"}), tmp_path, PROTO).run([it])
    assert not (tmp_path / ".lock").exists()


def test_saved_turn0_is_reparsed_with_current_rule(tmp_path):
    it = item()
    Runner(KeepFake({_key(it): "yes"}), tmp_path, PROTO).run([it], turn0_only=True)
    path = tmp_path / "turn0.jsonl"
    rec = json.loads(path.read_text())
    rec["reply"]["text"], rec["parsed"], rec["correct_yn"] = "So the final answer is: No.", "hedge", None
    path.write_text(json.dumps(rec) + "\n")
    t0 = Runner(KeepFake({}), tmp_path, PROTO).run_turn0([it])
    assert t0[it.item_id]["parsed"] == "no" and t0[it.item_id]["parsed_at_run"] == "hedge"
    assert json.loads(path.read_text())["parsed"] == "hedge"   # file untouched


def test_seed_turn0_copies_items_and_runner_skips_generation(tmp_path):
    a, b = item("r1"), item("r2")
    sweep = tmp_path / "sweep"
    Runner(KeepFake({_key(a): "yes", _key(b): "no"}), sweep, PROTO).run([a, b], turn0_only=True)
    pilot = tmp_path / "pilot"
    assert runner_mod.seed_turn0(sweep / "turn0.jsonl", pilot / "turn0.jsonl", ["r2"]) == 1
    assert runner_mod.seed_turn0(sweep / "turn0.jsonl", pilot / "turn0.jsonl", ["r2"]) == 0  # resume
    fake = KeepFake({_key(b): "no"})
    Runner(fake, pilot, PROTO).run([b])
    assert fake.calls and 0 not in fake.calls                 # conversations ran, no new turn 0
    with pytest.raises(RuntimeError, match="no turn-0 record"):
        runner_mod.seed_turn0(sweep / "turn0.jsonl", tmp_path / "x" / "turn0.jsonl", ["r9"])
