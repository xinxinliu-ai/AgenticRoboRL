"""Two simulated sampling nodes sharing one pool directory on one machine.

Real pool workers and the real controller-side ``dispatch``; only the robot rollout is replaced by a
small fake that writes evaluation episodes the way ``robot_rollout.py`` does (scratch first, then the
shared ``--persist-output``), so no GPU, simulator or model is needed.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

FAKE_ROLLOUT = r'''
import argparse, hashlib, json, os, shutil, sys
from pathlib import Path
CONTROL = Path(__CONTROL__)
p = argparse.ArgumentParser()
for flag in ("--config", "--domain", "--cells", "--output", "--persist-output", "--policy-version"):
    p.add_argument(flag, required=True)
a, _ = p.parse_known_args()
output, persist = Path(a.output), Path(a.persist_output)
output.mkdir(parents=True, exist_ok=True)
persist.mkdir(parents=True, exist_ok=True)
ran = []
def record():
    with (CONTROL / "invocations.jsonl").open("a") as log:
        log.write(json.dumps({"node": os.environ.get("MOPD_NODE_ID"), "output": str(output), "ran": ran,
                              "HARNESS_VLA_ROOT": os.environ.get("HARNESS_VLA_ROOT"),
                              "ROBOCASA_WORK_ROOT": os.environ.get("ROBOCASA_WORK_ROOT")}) + "\n")
for cell in json.loads(Path(a.cells).read_text()):
    name = "ep_" + hashlib.sha256(json.dumps(cell, sort_keys=True).encode()).hexdigest()[:16]
    if any(persist.parent.glob(f"pool_slot_*/{name}/CELL_COMPLETE.json")):
        continue  # finished by an earlier attempt of this job: never redo it
    fail_flag = CONTROL / f"fail_once_{persist.name}"
    if ran and fail_flag.exists():
        fail_flag.unlink()
        record()
        sys.exit(3)
    ep = output / name
    ep.mkdir()
    (ep / "transcript_0.json").write_text(json.dumps({"solved": False}))
    if a.domain == "robocasa":
        (ep / "result_robocasa.json").write_text(json.dumps({"success": False, "valid": True}))
    (ep / "CELL_COMPLETE.json").write_text(json.dumps(
        {"recorded_calls": 0, "policy_version": a.policy_version, "cell": cell}))
    (ep / "COMPLETE").write_text("fake\n")
    shutil.copytree(ep, persist / name)
    ran.append(name)
record()
(persist / "rollout_status.json").write_text(json.dumps({"status": "complete"}))
'''

LIBERO = [{"suite": "libero_goal", "task": t, "seed": s} for t in (0, 1) for s in (1, 2)]
ROBOCASA = [{"task_name": n, "seed": s} for n in ("TurnOnStove", "CloseFridge") for s in (1, 2)]


class TwoNodeCluster:
    """node-0 owns slots 0-1 and node-1 owns slots 2-3; slot 0/2 sample LIBERO, 1/3 RoboCasa."""

    def __init__(self, tmp_path):
        self.tmp = tmp_path
        self.head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
        self.pool = tmp_path / 'shared/pool'
        # The run output is deliberately NOT <pool>/../runs.
        self.run_output = tmp_path / 'elsewhere/run'
        self.control = tmp_path / 'control'
        self.control.mkdir()
        fake_code = tmp_path / 'fake_code'
        fake = fake_code / 'agenticroborl/trainer/mopd/robot_rollout.py'
        fake.parent.mkdir(parents=True)
        fake.write_text(FAKE_ROLLOUT.replace('__CONTROL__', repr(str(self.control))))
        config = tmp_path / 'config.json'
        config.write_text('{}')
        self.config = config
        self.deployment = {
            'commit': self.head, 'sampling_pool': str(self.pool), 'sampling_nodes': ['node-0', 'node-1'],
            'gpus_per_node': 2, 'episodes_per_gpu': 2, 'sampling_code': str(fake_code),
            'sampling_scratch': str(tmp_path / 'node_local/episodes'),
            'train_python': sys.executable, 'inference_python': sys.executable,
            'libero_pro_python': sys.executable, 'robocasa_python': sys.executable,
            'libero_code': str(fake_code), 'robocasa_code': str(fake_code),
            'environment': {'HARNESS_VLA_ROOT': str(tmp_path / 'harness_vla'),
                            'ROBOCASA_WORK_ROOT': str(tmp_path / 'robocasa_work')},
        }
        self.workers = {}

    def start_worker(self, slot):
        node = self.deployment['sampling_nodes'][slot // 2]
        env = {k: v for k, v in os.environ.items() if k not in ('HARNESS_VLA_ROOT', 'ROBOCASA_WORK_ROOT')}
        env.update(MOPD_NODE_ID=node, HOME=str(self.tmp / f'home_{node}'),
                   MOPD_POOL_LOCAL_ROOT=str(self.tmp / f'{node}_local/pool_workers'))
        self.workers[slot] = subprocess.Popen(
            [sys.executable, '-m', 'agenticroborl.trainer.mopd.pool', '--pool', str(self.pool),
             '--slot', str(slot), '--pod', node, '--commit', self.head],
            cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        heartbeat = self.pool / 'workers' / f'slot_{slot:02d}.json'
        deadline = time.monotonic() + 30
        while not (heartbeat.exists() and json.loads(heartbeat.read_text())['pid'] == self.workers[slot].pid):
            assert self.workers[slot].poll() is None, self.workers[slot].communicate()
            assert time.monotonic() < deadline, 'worker never reported a heartbeat'
            time.sleep(0.1)

    def sample(self):
        """The controller's distributed sampling stage, as multi_round runs it (also on --resume-run)."""
        from agenticroborl.trainer.mopd.pool import dispatch

        def status(stage, **values):
            self.run_output.mkdir(parents=True, exist_ok=True)
            (self.run_output / 'status.json').write_text(json.dumps(dict(values, stage=stage)))
        base = self.run_output / 'r001/evaluation'
        base.mkdir(parents=True, exist_ok=True)
        return dispatch(self.run_output, base, {'libero_pro': LIBERO, 'robocasa': ROBOCASA}, 'eval-policy',
                        self.config, self.deployment, status)

    def invocations(self):
        return [json.loads(line) for line in (self.control / 'invocations.jsonl').read_text().splitlines()]

    def stop(self):
        for p in self.workers.values():
            if p.poll() is None:
                p.terminate()
                p.wait(timeout=30)


@pytest.fixture
def cluster(tmp_path, monkeypatch):
    # Only shortens the controller's polling interval; the workers run unmodified in subprocesses.
    real_sleep = time.sleep
    monkeypatch.setattr(time, 'sleep', lambda s: real_sleep(min(s, 0.5)))
    c = TwoNodeCluster(tmp_path)
    yield c
    c.stop()


def test_two_nodes_sample_with_deployment_env_and_scratch_then_exit_when_run_completes(cluster):
    from agenticroborl.trainer.mopd.pool import mark_run_complete
    # A completion marker left by an earlier run on the same pool must not stop the new workers.
    mark_run_complete(cluster.pool, cluster.tmp / 'earlier_run')
    for slot in range(4):
        cluster.start_worker(slot)
    roots = cluster.sample()

    calls = cluster.invocations()
    assert sorted(c['node'] for c in calls) == ['node-0', 'node-0', 'node-1', 'node-1']
    # deployment["environment"] reaches the rollout although no worker shell exported it.
    assert {c['HARNESS_VLA_ROOT'] for c in calls} == {str(cluster.tmp / 'harness_vla')}
    assert {c['ROBOCASA_WORK_ROOT'] for c in calls} == {str(cluster.tmp / 'robocasa_work')}
    # Episodes are written under sampling_scratch first, then published to the shared run directory.
    scratch = cluster.tmp / 'node_local/episodes'
    assert all(Path(c['output']).parent == scratch for c in calls)
    assert len(list(scratch.glob('*/ep_*/CELL_COMPLETE.json'))) == 8
    for domain, cells in (('libero_pro', LIBERO), ('robocasa', ROBOCASA)):
        assert len(list(roots[domain].glob('pool_slot_*/ep_*/CELL_COMPLETE.json'))) == len(cells)
    assert not any(cluster.tmp.glob('home_*/mopd_continue/episodes'))
    assert json.loads((cluster.run_output / 'status.json').read_text())['pool_jobs_complete'] == 4

    assert all(p.poll() is None for p in cluster.workers.values()), 'workers must wait for more jobs'
    # The run ends in a directory that is not <pool>/../runs; the workers still stop on their own.
    mark_run_complete(cluster.pool, cluster.run_output)
    for p in cluster.workers.values():
        assert p.wait(timeout=30) == 0, p.communicate()


def test_failed_job_recovers_after_worker_restart_without_redoing_finished_episodes(cluster):
    # The node-1 LIBERO job finishes its first episode, then its sampler crashes once.
    (cluster.control / 'fail_once_pool_slot_02').touch()
    for slot in range(4):
        cluster.start_worker(slot)
    with pytest.raises(RuntimeError, match='Pool job failed without retry: r001_evaluation_02'):
        cluster.sample()
    assert cluster.workers[2].wait(timeout=30) != 0  # a failed job takes its worker down

    # Documented recovery: bring the worker back with the same MOPD_NODE_ID, delete the failed
    # job's result, rerun the controller.
    cluster.start_worker(2)
    (cluster.pool / 'results/r001_evaluation_02.json').unlink()
    roots = cluster.sample()

    ran = [name for c in cluster.invocations() for name in c['ran']]
    assert len(ran) == len(set(ran)) == 8, 'every episode runs exactly once across the failure'
    for domain, cells in (('libero_pro', LIBERO), ('robocasa', ROBOCASA)):
        assert len(list(roots[domain].glob('pool_slot_*/ep_*/CELL_COMPLETE.json'))) == len(cells)
    assert json.loads((cluster.pool / 'results/r001_evaluation_02.json').read_text())['status'] == 'complete'


def test_episode_scratch_defaults_to_the_previous_home_location(monkeypatch, tmp_path):
    from agenticroborl.trainer.mopd.pool import episode_scratch
    monkeypatch.setenv('HOME', str(tmp_path))
    assert episode_scratch({}) == tmp_path / 'mopd_continue/episodes'
    assert episode_scratch({'sampling_scratch': '/local/scratch/episodes'}) == Path('/local/scratch/episodes')
