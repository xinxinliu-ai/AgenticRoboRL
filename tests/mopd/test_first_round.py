"""Publishing and planning behavior of the bounded overnight round."""
from pathlib import Path
import json
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "rl"))
from agenticroborl.trainer.mopd.first_round import persist, persist_sources, verify_existing_sources


def test_persistence_checks_payload_and_refuses_overwrite(tmp_path):
    source = tmp_path / "source"
    (source / "dcp").mkdir(parents=True)
    (source / "dcp/shard").write_bytes(b"optimizer state" * 100)
    (source / "model").write_bytes(b"weights")
    (source / "COMPLETE").write_text("complete\n")
    dest = tmp_path / "durable"
    persist(source, dest)
    assert (dest / "dcp/shard").read_bytes() == (source / "dcp/shard").read_bytes()
    assert (dest / "COMPLETE").read_text() == "complete\n"
    assert set(json.loads((dest / "PERSISTENCE_SHA256.json").read_text())) == {"model", "dcp/shard"}
    with pytest.raises(FileExistsError):
        persist(source, dest)


def test_copy_corruption_cannot_publish_complete(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "model").write_bytes(b"weights")
    (source / "COMPLETE").write_text("complete")
    def corrupt(src, dst):
        Path(dst).write_bytes(b"damaged")
    monkeypatch.setattr("agenticroborl.trainer.mopd.first_round.shutil.copyfile", corrupt)
    dest = tmp_path / "durable"
    with pytest.raises(ValueError, match="checksum"):
        persist(source, dest)
    assert not dest.exists() and not (tmp_path / "durable.partial/COMPLETE").exists()


def test_first_round_dry_run_needs_no_remote_models(tmp_path):
    script = Path(__file__).resolve().parents[2] / "agenticroborl/trainer/mopd/first_round.py"
    args = [sys.executable, str(script)]
    for flag in ["pilot-status", "config", "deployment", "output", "persist-root", "train-python",
                 "libero-python", "robocasa-python", "robocasa-code", "verl-src"]:
        args += ["--" + flag, str(tmp_path / flag)]
    result = subprocess.run(args + ["--gpus", "0,1,2,3"], check=True, capture_output=True, text=True)
    assert json.loads(result.stdout)["status"] == "plan_only"
    assert not list(tmp_path.iterdir())


def test_source_backup_requires_both_verified_originals(tmp_path):
    student, teacher = tmp_path / "student", tmp_path / "teacher"
    for source in (student, teacher):
        source.mkdir()
        (source / "model.safetensors").write_bytes(b"source model")
        (source / "COMPLETE").write_text("download checked")
    cfg = {"student_model": str(student), "teachers": {"robocasa": str(teacher)}}
    target = tmp_path / "durable"
    with pytest.raises(ValueError, match="verified original"):
        persist_sources(cfg, target)
    assert not target.exists()
    for source in (student, teacher):
        (source / "MOPD_SOURCE.json").write_text("{}")
    (student / "SYNTHETIC_SMOKE_ONLY.json").write_text("{}")
    with pytest.raises(ValueError, match="verified original"):
        persist_sources(cfg, target)
    (student / "SYNTHETIC_SMOKE_ONLY.json").unlink()
    persist_sources(cfg, target)
    assert (target / "source_models/student_init/COMPLETE").is_file()
    assert (target / "source_models/robocasa_teacher/COMPLETE").is_file()


def test_existing_durable_sources_reject_changes_and_partial_verification(tmp_path):
    models = {}
    for name in ("student_init", "libero_teacher", "robocasa_teacher"):
        source = tmp_path / name
        source.mkdir()
        model = source / "model.safetensors"
        model.write_bytes(b"weights")
        models[name] = {"path": str(source), "sha256": "a" * 64, "bytes": model.stat().st_size,
                       "mtime_ns": model.stat().st_mtime_ns, "tensor_count": 760, "finite_samples": True}
    cfg = {"student_model": models["student_init"]["path"], "teachers": {
        "libero_pro": models["libero_teacher"]["path"], "robocasa": models["robocasa_teacher"]["path"]}}
    evidence = {"stage": "validating", "durable_root": str(tmp_path), "models": models}
    manifest = tmp_path / "verified.json"
    manifest.write_text(json.dumps(evidence))
    with pytest.raises(ValueError, match="incomplete"):
        verify_existing_sources(cfg, manifest)
    evidence["stage"] = "verified_original_sources"
    manifest.write_text(json.dumps(evidence))
    assert verify_existing_sources(cfg, manifest) == evidence
    (tmp_path / "robocasa_teacher/model.safetensors").write_bytes(b"replaced weights")
    with pytest.raises(ValueError, match="changed"):
        verify_existing_sources(cfg, manifest)


def test_checkpoint_reads_optimizer_payload_and_rejects_wrong_provenance(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from safetensors.torch import save_file
    from torch.distributed.checkpoint import save
    from torch.distributed.checkpoint.state_dict import get_state_dict
    from agenticroborl.trainer.mopd.first_round import verify_checkpoint
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    sd_model, sd_optim = get_state_dict(model, optimizer)
    save({"model": sd_model, "optim": sd_optim}, checkpoint_id=str(tmp_path / "dcp"))
    save_file(model.state_dict(), str(tmp_path / "model.safetensors"))
    log = {"trainer": "verl_mopd", "synthetic_smoke_only": False, "steps": 1,
           "history": [{"loss": 0.2, "grad_norm": 1.0}]}
    (tmp_path / "round_log.json").write_text(json.dumps(log))
    (tmp_path / "COMPLETE").touch()
    assert verify_checkpoint(tmp_path) == dict(log, verified_optimizer_step=1.0)
    assert json.loads((tmp_path / "round_log.json").read_text()) == log
    with pytest.raises(ValueError, match="provenance"):
        verify_checkpoint(tmp_path, synthetic=True)
    shard = next((tmp_path / "dcp").glob("*.distcp"))
    shard.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="truncated"):
        verify_checkpoint(tmp_path)
