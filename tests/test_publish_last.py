"""publish_last: the final checkpoint replaces last/ only after a verified copy, and a failure keeps the old last/."""
from pathlib import Path

import pytest

import agenticroborl.trainer.sft.publish_last as P


def make_ckpt(root: Path, name: str, payload: str, complete: bool = True) -> Path:
    d = root / name
    (d / "dcp").mkdir(parents=True)
    (d / "model.safetensors").write_text("weights " + payload)
    (d / "config.json").write_text("{}")
    (d / "dcp" / "__0_0.distcp").write_text("shard " + payload)
    if complete:
        (d / "COMPLETE").write_text("step\n")
    return d


def content(d: Path) -> dict:
    return {str(p.relative_to(d)): p.read_text() for p in sorted(d.rglob("*")) if p.is_file()}


def leftovers(mirror: Path) -> list:
    return sorted(p.name for p in mirror.iterdir() if p.name.startswith((P.TMP_PREFIX, P.OLD_PREFIX, P.TRASH_PREFIX)))


def test_first_publish(tmp_path):
    src = make_ckpt(tmp_path, "checkpoint-10", "A")
    last = P.publish_last(src, tmp_path)
    assert last == tmp_path / "last"
    assert content(last) == {**{k: v for k, v in content(src).items() if k != "COMPLETE"}, "COMPLETE": "last\n"}
    assert leftovers(tmp_path) == []


def test_republish_replaces_instead_of_nesting(tmp_path):
    P.publish_last(make_ckpt(tmp_path, "checkpoint-10", "A"), tmp_path)
    P.publish_last(make_ckpt(tmp_path, "checkpoint-20", "B"), tmp_path)
    last = tmp_path / "last"
    assert not (last / "checkpoint-20").exists()  # the old cp -r bug
    assert (last / "model.safetensors").read_text() == "weights B"
    assert (last / "dcp" / "__0_0.distcp").read_text() == "shard B"
    assert leftovers(tmp_path) == []


def test_source_without_complete_is_refused(tmp_path):
    P.publish_last(make_ckpt(tmp_path, "checkpoint-10", "A"), tmp_path)
    before = content(tmp_path / "last")
    with pytest.raises(FileNotFoundError):
        P.publish_last(make_ckpt(tmp_path, "checkpoint-20", "B", complete=False), tmp_path)
    assert content(tmp_path / "last") == before
    assert leftovers(tmp_path) == []


@pytest.mark.parametrize("mode", ["sha256", "size"])
def test_corrupt_copy_keeps_old_last(tmp_path, mode):
    P.publish_last(make_ckpt(tmp_path, "checkpoint-10", "A"), tmp_path)
    before = content(tmp_path / "last")

    def bad_copy(s, d, **kw):  # truncated shard for "size", same-size garbage for "sha256"
        out = P.shutil.copy2(s, d, **kw)
        if s.endswith(".distcp"):
            text = Path(s).read_text()
            Path(d).write_text(text[:-1] if mode == "size" else "x" * len(text))
        return out

    with pytest.raises(ValueError):
        P.publish_last(make_ckpt(tmp_path, "checkpoint-20", "B"), tmp_path, verify=mode, copy_function=bad_copy)
    assert content(tmp_path / "last") == before
    assert leftovers(tmp_path) == []


def test_missing_file_in_copy_is_detected(tmp_path):
    def skip_config(s, d, **kw):
        if s.endswith("config.json"):
            return d
        return P.shutil.copy2(s, d, **kw)

    with pytest.raises(ValueError, match="file set differs"):
        P.publish_last(make_ckpt(tmp_path, "checkpoint-10", "A"), tmp_path, copy_function=skip_config)
    assert not (tmp_path / "last").exists()
    assert leftovers(tmp_path) == []


def test_failed_swap_restores_old_last(tmp_path, monkeypatch):
    P.publish_last(make_ckpt(tmp_path, "checkpoint-10", "A"), tmp_path)
    before = content(tmp_path / "last")
    real = P._rename

    def failing(a, b):
        if Path(a).name.startswith(P.TMP_PREFIX):
            raise OSError("simulated rename failure")
        real(a, b)

    monkeypatch.setattr(P, "_rename", failing)
    with pytest.raises(OSError, match="simulated"):
        P.publish_last(make_ckpt(tmp_path, "checkpoint-20", "B"), tmp_path)
    assert content(tmp_path / "last") == before
    assert leftovers(tmp_path) == []


def test_extra_file_in_copy_is_detected(tmp_path):
    def add_stray(s, d, **kw):
        out = P.shutil.copy2(s, d, **kw)
        if s.endswith("config.json"):
            Path(d).with_name("stray.bin").write_text("x")
        return out

    with pytest.raises(ValueError, match="file set differs"):
        P.publish_last(make_ckpt(tmp_path, "checkpoint-10", "A"), tmp_path, copy_function=add_stray)
    assert not (tmp_path / "last").exists()
    assert leftovers(tmp_path) == []


def test_unknown_verify_mode_is_refused_before_copying(tmp_path, monkeypatch):
    monkeypatch.setenv("SFT_LAST_VERIFY", "md5")
    copied = []
    with pytest.raises(ValueError, match="unknown verify mode"):
        P.publish_last(make_ckpt(tmp_path, "checkpoint-10", "A"), tmp_path,
                       copy_function=lambda s, d, **kw: copied.append(s))
    assert copied == []


def kill_between_moves(mirror: Path) -> None:
    """State left by a process killed after moving last aside, before moving the new copy in."""
    (mirror / "last").rename(mirror / (P.OLD_PREFIX + "00000000000000000002-dead"))
    (mirror / (P.TMP_PREFIX + "00000000000000000002-dead")).mkdir()


def test_next_publish_recovers_after_kill_between_moves(tmp_path):
    P.publish_last(make_ckpt(tmp_path, "checkpoint-10", "A"), tmp_path)
    kill_between_moves(tmp_path)
    P.publish_last(make_ckpt(tmp_path, "checkpoint-20", "B"), tmp_path)
    assert (tmp_path / "last" / "model.safetensors").read_text() == "weights B"
    assert leftovers(tmp_path) == []


def test_recovery_happens_even_if_next_source_is_incomplete(tmp_path):
    P.publish_last(make_ckpt(tmp_path, "checkpoint-10", "A"), tmp_path)
    before = content(tmp_path / "last")
    kill_between_moves(tmp_path)
    with pytest.raises(FileNotFoundError):
        P.publish_last(make_ckpt(tmp_path, "checkpoint-20", "B", complete=False), tmp_path)
    assert content(tmp_path / "last") == before
    assert leftovers(tmp_path) == []


def test_half_deleted_directory_is_never_restored(tmp_path, monkeypatch):
    """A delete interrupted part-way (e.g. .nfs* files held open) must not come back as last/."""
    P.publish_last(make_ckpt(tmp_path, "checkpoint-10", "A"), tmp_path)
    P.publish_last(make_ckpt(tmp_path, "checkpoint-20", "B"), tmp_path)
    good = content(tmp_path / "last")
    # a half-deleted earlier last/, as left by an interrupted delete
    junk = tmp_path / (P.TRASH_PREFIX + "00000000000000000009-junk")
    junk.mkdir()
    (junk / ".nfs0001").write_text("")
    kill_between_moves(tmp_path)
    P._recover(tmp_path)
    assert content(tmp_path / "last") == good
    assert leftovers(tmp_path) == []

    # every delete of a previous last/ goes through the trash name, so it can only ever leave trash behind
    seen = []
    real = P._remove
    monkeypatch.setattr(P, "_remove", lambda p: (seen.append(p.name), real(p)))
    P.publish_last(make_ckpt(tmp_path, "checkpoint-30", "C"), tmp_path)  # final delete of the old last/
    P.shutil.copytree(tmp_path / "last", tmp_path / (P.OLD_PREFIX + "00000000000000000001-stale"))
    P._recover(tmp_path)  # a stale backup next to a valid last/
    assert len(seen) == 2 and all(n.startswith(P.TRASH_PREFIX) for n in seen), seen
    assert leftovers(tmp_path) == []


def test_newest_backup_wins_when_several_exist(tmp_path):
    a = make_ckpt(tmp_path, "checkpoint-10", "A")
    b = make_ckpt(tmp_path, "checkpoint-20", "B")
    P.shutil.copytree(a, tmp_path / (P.OLD_PREFIX + "00000000000000000001-old"))
    P.shutil.copytree(b, tmp_path / (P.OLD_PREFIX + "00000000000000000002-new"))
    P._recover(tmp_path)
    assert content(tmp_path / "last") == content(b)
    assert leftovers(tmp_path) == []


def test_symlinked_last_is_replaced_and_target_kept(tmp_path):
    target = make_ckpt(tmp_path, "elsewhere", "A")
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    (mirror / "last").symlink_to(target)
    P.publish_last(make_ckpt(mirror, "checkpoint-20", "B"), mirror)
    assert not (mirror / "last").is_symlink()
    assert (mirror / "last" / "model.safetensors").read_text() == "weights B"
    assert (target / "model.safetensors").read_text() == "weights A"
    assert leftovers(mirror) == []
    # a dangling symlink as last/ is replaced too
    (mirror / "last").rename(tmp_path / "moved")
    (mirror / "last").symlink_to(tmp_path / "gone")
    P.publish_last(make_ckpt(mirror, "checkpoint-30", "C"), mirror)
    assert (mirror / "last" / "model.safetensors").read_text() == "weights C"
    assert leftovers(mirror) == []


def test_trainers_use_publish_last():
    root = Path(__file__).resolve().parents[1] / "agenticroborl/trainer/sft"
    for name in ("rpent", "capx", "mopd"):
        text = (root / name / "train_fsdp.py").read_text()
        assert "publish_last(" in text and '"cp", "-r", src' not in text, name
        # published by rank 0 after the process group is destroyed, so other ranks never wait on it
        assert text.index("dist.destroy_process_group()") < text.index("publish_last(os.path"), name
