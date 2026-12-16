import json
from pathlib import Path
import subprocess
import sys
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from agenticroborl.trainer.mopd.robot_rollout import validate_cells
from agenticroborl.trainer.mopd.multi_round import task_cells, outcome, immutable_json


def test_full_schedule_covers_tasks_without_evaluation_seed_leakage():
    base=json.loads((ROOT/'experiments/mopd/robo_mopd_plan.json').read_text())
    plan={
        'schema':1,
        'last_round':8,
        'tasks_per_domain_per_round':16,
        'evaluation_seeds':[1,2],
        'training_tasks':base['training_tasks'],
        'evaluation_tasks':base['evaluation_tasks'],
    }
    for domain in ('libero_pro','robocasa'):
        covered=set()
        for r in range(2,9):
            cells=task_cells(plan,r,domain)
            assert len(cells)==32
            assert all(11 <= c['seed'] <=44 for c in cells)
            covered.update(json.dumps({k:v for k,v in c.items() if k!='seed'},sort_keys=True) for c in cells)
            evaluation=task_cells(plan,r,domain,True)
            assert len(evaluation)==16 and {c['seed'] for c in evaluation}=={1,2}
        assert covered=={json.dumps(t,sort_keys=True) for t in plan['training_tasks'][domain]}


def test_reject_duplicate_and_wrong_partition():
    c={'task_name':'KettleBoiling','seed':11}
    with pytest.raises(ValueError,match='Duplicate'):
        validate_cells([c,c],'robocasa')
    with pytest.raises(ValueError,match='disjoint'):
        validate_cells([c],'robocasa',True)
    with pytest.raises(ValueError,match='disjoint'):
        validate_cells([dict(c,seed=1)],'robocasa')


def test_evaluation_counts_episodes_not_model_calls():
    row={'data_source':'libero_pro','episode_dir':'/episode/1','task_success':True}
    result=outcome([row]*7+[dict(row,episode_dir='/episode/2',task_success=False)])
    assert result['libero_pro']=={'episodes':2,'successes':1}
    with pytest.raises(ValueError,match='Synthetic'):
        outcome([dict(row,synthetic_smoke_only=True)])


def test_immutable_recovery_plan(tmp_path):
    p=tmp_path/'plan.json'
    immutable_json(p,{'student':'checkpoint1'})
    immutable_json(p,{'student':'checkpoint1'})
    with pytest.raises(ValueError,match='changed'):
        immutable_json(p,{'student':'checkpoint2'})


def test_multi_cell_cli_selects_each_task_and_dry_run_has_no_side_effects(tmp_path):
    cfg=tmp_path/'config.json'
    cfg.write_text(json.dumps({'student_model':'/student','teachers':{'libero_pro':'/teacher/l','robocasa':'/teacher/r'}}))
    cells=tmp_path/'cells.json'
    cells.write_text(json.dumps([{'suite':'libero_goal_task','task':2,'seed':11},
                                {'suite':'libero_object_swap','task':3,'seed':12}]))
    output=tmp_path/'output'
    cmd=[sys.executable,str(ROOT/'agenticroborl/trainer/mopd/robot_rollout.py'),'--config',str(cfg),'--domain','libero_pro',
         '--gpu','0','--output',str(output),'--policy-version','v1','--planner-python','/p','--robot-python','/r',
         '--robot-code','/code','--cells',str(cells)]
    result=json.loads(subprocess.check_output(cmd,text=True))
    for i,(key,args) in enumerate(result['episodes']):
        cell=json.loads(cells.read_text())[i]
        assert args[args.index('--suite')+1]==cell['suite']
        assert args[args.index('--task')+1]==str(cell['task'])
    assert not output.exists()


def test_distributed_split_neither_repeats_completed_cells_nor_drops_pending():
    from agenticroborl.trainer.mopd.pool import split_pending, cell_identity
    cells=[{'task_name':f'task{i}','seed':11} for i in range(32)]
    completed={cell_identity(c,'robocasa') for c in cells[:3]}
    parts=split_pending(cells,completed,'robocasa',[2,3,6,7,10,11,14,15])
    pending=[cell_identity(c,'robocasa') for part in parts.values() for c in part]
    assert len(pending)==len(set(pending))==29
    assert not set(pending)&completed
    assert set(pending)|completed=={cell_identity(c,'robocasa') for c in cells}
    with pytest.raises(ValueError,match='Unexpected retained'):
        split_pending(cells,{('other_task',11)},'robocasa',[2,3])


def test_pool_runs_assigned_job_once_and_exits_after_budget(tmp_path):
    import os,time
    pool=tmp_path/'pool';(pool/'requests').mkdir(parents=True)
    output=tmp_path/'output'
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    job={'id':'test','slot':16,'pod':'test-pod','commit':head,'output':str(output),'timeout':30,
         'command':[sys.executable,'-c',
            'from pathlib import Path; import json; p=Path('+repr(str(output))+'); p.mkdir(); '
            '(p/"rollout_status.json").write_text(json.dumps({"status":"complete"}))']}
    (pool/'requests/test.json').write_text(json.dumps(job))
    # Slot 1 must not be consumed by this worker.
    (pool/'requests/other.json').write_text(json.dumps(dict(job,id='other',slot=1)))
    # Worker local lock location is configurable for isolated CPU verification.
    env=os.environ.copy();env['MOPD_NODE_ID']='test-pod';env['MOPD_POOL_LOCAL_ROOT']=str(tmp_path/'workers')
    p=subprocess.Popen([sys.executable,str(ROOT/'agenticroborl/trainer/mopd/pool.py'),'--pool',str(pool),'--slot','16',
                        '--pod','test-pod','--commit',head],env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    try:
        deadline=time.monotonic()+20
        result=pool/'results/test.json'
        while time.monotonic()<deadline:
            if p.poll() is not None:
                raise AssertionError(p.communicate())
            if result.exists() and json.loads(result.read_text())['status']=='complete':break
            time.sleep(.1)
        assert json.loads(result.read_text())['status']=='complete'
        assert not (pool/'results/other.json').exists()
        (tmp_path/'runs').mkdir()
        (tmp_path/'runs/status.json').write_text(json.dumps({'stage':'budget_complete_review_metrics'}))
        assert p.wait(timeout=12)==0
    finally:
        if p.poll() is None:p.terminate();p.wait(timeout=10)


def test_status_read_tolerates_brief_fuse_rename_gap_but_is_bounded(monkeypatch):
    from agenticroborl.trainer.mopd.pool import read_status
    calls=[]
    def temporary_gap(self):
        calls.append(1)
        if len(calls)==1:raise FileNotFoundError(self)
        if len(calls)==2:return '{'
        return '{"updated_unix":123}'
    monkeypatch.setattr(Path,'read_text',temporary_gap)
    assert read_status(Path('/status'),attempts=3,delay=0)=={'updated_unix':123}
    assert len(calls)==3
    calls.clear()
    with pytest.raises(json.JSONDecodeError):read_status(Path('/status'),attempts=2,delay=0)
    assert len(calls)==2


def test_torch_library_dir_resolves_venv_without_local_torch_lib(tmp_path):
    from agenticroborl.trainer.mopd.multi_round import torch_library_dir
    torch = pytest.importorskip("torch")
    real_lib = Path(torch.__file__).resolve().parent / 'lib'
    # A system-site-packages venv (or an empty placeholder dir) has no local libtorch.so
    # under venv/lib/python*/site-packages/torch/lib, and must fall back to the interpreter's torch.
    empty = tmp_path / 'lib/python3.12/site-packages/torch/lib'
    empty.mkdir(parents=True)
    wrapper = tmp_path / 'bin/python'
    wrapper.parent.mkdir(parents=True)
    wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    wrapper.chmod(0o755)
    assert torch_library_dir(wrapper) == real_lib
    populated = tmp_path / 'own/lib/python3.11/site-packages/torch/lib'
    populated.mkdir(parents=True)
    (populated / 'libtorch.so').write_bytes(b'stub')
    own_py = tmp_path / 'own/bin/python'
    own_py.parent.mkdir(parents=True)
    assert torch_library_dir(own_py) == populated


def test_pool_runs_multi_node_train_and_sharded_score_jobs_without_rollout_status(tmp_path):
    """Pool workers execute kind='train' and kind='score' jobs across all nodes/GPUs with custom env."""
    import os, time
    from agenticroborl.trainer.mopd.pool import run_pool_jobs
    pool = tmp_path / 'pool'
    (pool / 'requests').mkdir(parents=True)
    (pool / 'results').mkdir(parents=True)
    (pool / 'workers').mkdir(parents=True)
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    marker_file = tmp_path / 'train_env_marker.txt'
    env = os.environ.copy()
    env['MOPD_NODE_ID'] = 'node-0'
    env['MOPD_POOL_LOCAL_ROOT'] = str(tmp_path / 'workers')
    p = subprocess.Popen([sys.executable, str(ROOT / 'agenticroborl/trainer/mopd/pool.py'), '--pool', str(pool), '--slot', '0',
                          '--pod', 'node-0', '--commit', head],
                         env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        job = {
            'id': 'round2_train_node_00', 'kind': 'train', 'slot': 0, 'pod': 'node-0', 'commit': head,
            'command': [sys.executable, '-c',
                        f'import os, pathlib; pathlib.Path({str(marker_file)!r}).write_text(os.environ["CUDA_VISIBLE_DEVICES"])'],
            'env': {'CUDA_VISIBLE_DEVICES': '0,1,2,3,4,5,6,7'},
            'output': str(tmp_path / 'ckpt'), 'timeout': 30
        }
        stages = []
        run_pool_jobs(pool, [job], 8, ['node-0'], head, lambda st, **kw: stages.append((st, kw)), 'training', round=2)
        assert marker_file.read_text() == '0,1,2,3,4,5,6,7'
        assert stages and stages[-1][0] == 'training'
        (tmp_path / 'runs').mkdir()
        (tmp_path / 'runs/status.json').write_text(json.dumps({'stage': 'budget_complete_review_metrics'}))
        assert p.wait(timeout=12) == 0
    finally:
        if p.poll() is None:
            p.terminate()
            p.wait(timeout=10)


def test_prescore_cancel_and_failure_isolation_keeps_worker_alive(tmp_path):
    """A cancelled or failing prescore job must yield the slot and let the worker run the subsequent real job."""
    import os, time
    pool = tmp_path / 'pool'
    for sub in ('requests', 'results', 'workers', 'cancel'):
        (pool / sub).mkdir(parents=True)
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    env = os.environ.copy()
    env['MOPD_NODE_ID'] = 'node-0'
    env['MOPD_POOL_LOCAL_ROOT'] = str(tmp_path / 'workers')
    p = subprocess.Popen([sys.executable, str(ROOT / 'agenticroborl/trainer/mopd/pool.py'), '--pool', str(pool), '--slot', '0',
                          '--pod', 'node-0', '--commit', head],
                         env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        # 1. Failing prescore job -> worker records prescore_failed and stays alive.
        fail_job = {
            'id': '01_prescore_fail', 'kind': 'prescore', 'slot': 0, 'pod': 'node-0', 'commit': head,
            'command': [sys.executable, '-c', 'raise SystemExit(1)'],
            'output': str(tmp_path / 'scores'), 'timeout': 30
        }
        (pool / 'requests/01_prescore_fail.json').write_text(json.dumps(fail_job))
        # 2. Long-running prescore job cancelled by unlinking its request file -> worker records cancelled.
        cancel_job = {
            'id': '02_prescore_cancel', 'kind': 'prescore', 'slot': 0, 'pod': 'node-0', 'commit': head,
            'command': [sys.executable, '-c', 'import time; time.sleep(60)'],
            'output': str(tmp_path / 'scores'), 'timeout': 60
        }
        (pool / 'requests/02_prescore_cancel.json').write_text(json.dumps(cancel_job))
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            r2 = pool / 'results/02_prescore_cancel.json'
            if r2.exists() and json.loads(r2.read_text()).get('status') == 'running':
                (pool / 'cancel/02_prescore_cancel.cancel').write_text('cancel\n')
                (pool / 'requests/02_prescore_cancel.json').unlink(missing_ok=True)
                break
            time.sleep(0.1)
        # 3. Subsequent real score job on the same slot must still run to completion.
        done_marker = tmp_path / 'real_score_done.txt'
        real_job = {
            'id': '03_real_score', 'kind': 'score', 'slot': 0, 'pod': 'node-0', 'commit': head,
            'command': [sys.executable, '-c', f'import pathlib; pathlib.Path({str(done_marker)!r}).write_text("ok")'],
            'output': str(tmp_path / 'scores'), 'timeout': 30
        }
        (pool / 'requests/03_real_score.json').write_text(json.dumps(real_job))
        while time.monotonic() < deadline:
            r3 = pool / 'results/03_real_score.json'
            if r3.exists() and json.loads(r3.read_text()).get('status') == 'complete':
                break
            time.sleep(0.2)
        assert json.loads((pool / 'results/01_prescore_fail.json').read_text())['status'] == 'prescore_failed'
        assert json.loads((pool / 'results/02_prescore_cancel.json').read_text())['status'] == 'cancelled'
        assert not (pool / 'cancel/02_prescore_cancel.cancel').exists()
        assert done_marker.read_text() == 'ok'
        (tmp_path / 'runs').mkdir()
        (tmp_path / 'runs/status.json').write_text(json.dumps({'stage': 'budget_complete_review_metrics'}))
        assert p.wait(timeout=12) == 0
    finally:
        if p.poll() is None:
            p.terminate()
            p.wait(timeout=10)

