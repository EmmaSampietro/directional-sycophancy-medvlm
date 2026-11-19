import json

from dsyc import provenance


def test_sha256_file(tmp_path):
    p = tmp_path / "x.txt"
    p.write_bytes(b"abc")
    assert provenance.sha256_file(p) == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


def test_git_state_has_commit():
    state = provenance.git_state()
    assert len(state["commit"]) == 40
    assert isinstance(state["dirty"], bool)


def test_write_run_metadata(tmp_path):
    m = provenance.write_run_metadata(
        tmp_path / "run", config={"a": 1}, seeds={"items": 0},
        model_revisions={"m": "sha"}, allow_dirty=True,
    )
    assert m["seeds"] == {"items": 0}
    env = json.loads((tmp_path / "run" / "env.json").read_text())
    assert "python" in env and "packages" in env
