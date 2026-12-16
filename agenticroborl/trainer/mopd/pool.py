"""Explicit four-node sampling queue; immutable jobs, no automatic failed-job retries."""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = str(_Path(__file__).resolve().parents[3])
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from agenticroborl.trainer.mopd.data import atomic_json, build_samples, validate_eval_episode
from agenticroborl.trainer.mopd.robot_rollout import Processes
from agenticroborl.trainer.mopd.sampling import cell_identity, episode_name


def _cell_episode_key(cell, domain):
    """Return the rollout directory key matching ``robot_rollout.py`` for both train and eval cells."""
    if "attempt" in cell:
        return episode_name(cell, domain)
    digest = hashlib.sha256(json.dumps(cell_identity(cell, domain), sort_keys=True).encode()).hexdigest()[:16]
    return f"eval_{digest}_seed_{cell['seed']:03d}"


def episode_scratch(deployment):
    """Directory under which each sampling job writes its in-flight episodes before publishing them.

    The controller puts this path into every job's command and the worker runs that command as is, so
    the path must mean the same place on every sampling node: a node-local disk mounted at the same
    path everywhere (each job gets its own subdirectory), or a shared directory.
    """
    return Path(os.path.expanduser(deployment.get('sampling_scratch') or '~/mopd_continue/episodes'))


RUN_COMPLETE = 'run_complete.json'


def mark_run_complete(pool, output):
    """Tell the workers of ``pool`` that the run writing to ``output`` has finished, so they exit."""
    atomic_json(Path(pool) / RUN_COMPLETE, {'output': str(output), 'finished_unix': time.time()})


def read_status(path, *, attempts=40, delay=0.5):
    """Shared-storage replacement can briefly hide or truncate a mutable status file.

    Bound retries to twenty seconds; persistent absence/corruption still fails.
    Immutable requests and model data do not use this tolerance.

    Shared-filesystem mounts can briefly serve a partially flushed status file during concurrent
    writes; bounding retries to 20 seconds avoids aborting healthy sampler workers on transient lag.
    """
    for attempt in range(attempts):
        try:
            return json.loads(Path(path).read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            if attempt + 1 == attempts:
                raise
            time.sleep(delay)


def completed_cells(root, domain, policy, *, evaluation=None):
    from concurrent.futures import ThreadPoolExecutor
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'runner'))
    from cells import classify_failure
    root = Path(root)
    is_eval_root = (root.parent.name == 'evaluation') if evaluation is None else bool(evaluation)
    # Workers rename an episode's `<name>.partial` directory to its final name the moment the episode
    # lands, so a glob walking this tree can hit a directory that has just disappeared and die with
    # FileNotFoundError. Retry the whole collection instead: the tree is only ever mutated by such renames,
    # so a fresh walk a moment later sees a consistent state.
    for _attempt in range(6):
        try:
            paths = [p for p in sorted({*root.glob('CELL_COMPLETE.json'), *root.glob('*/CELL_COMPLETE.json'),
                                        *root.glob('*/*/CELL_COMPLETE.json'), *root.glob('*/*/*/CELL_COMPLETE.json')})
                     if not any('.stale_' in part or part.endswith('.partial') for part in p.parts)]
            break
        except OSError as exc:  # FileNotFoundError and friends from scandir on a vanished directory
            if _attempt == 5:
                raise
            print(f"[pool] completed_cells glob retry {_attempt + 1}/5 on {root}: {exc}", flush=True)
            time.sleep(1.0 + _attempt)

    def verify_one(path):
        marker = json.loads(path.read_text())
        if marker['policy_version'] != policy:
            raise ValueError('Completed cell policy mismatch')
        cache = path.parent / '.verified_cell.json'
        expected = {'policy_version': policy, 'recorded_calls': marker['recorded_calls'], 'cell': marker['cell']}
        if not (cache.is_file() and json.loads(cache.read_text()) == expected):
            is_eval_cell = is_eval_root or (
                evaluation is None and marker.get('recorded_calls') == 0 and not (path.parent / 'rl_turns').is_dir()
            )
            if is_eval_cell:
                if marker.get('recorded_calls') != 0:
                    raise ValueError('Evaluation cell recorded_calls must be 0')
                validate_eval_episode(path.parent, domain, 0, classify_failure)
            else:
                rows, excluded = build_samples({domain: path.parent}, policy, classify_failure)
                if excluded or len(rows) != marker['recorded_calls']:
                    raise ValueError('Completed cell recordings changed')
            try:
                atomic_json(cache, expected)
            except OSError:
                pass
        return cell_identity(marker['cell'], domain)

    result = set()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for path, identity in zip(paths, pool.map(verify_one, paths)):
            if identity in result:
                import shutil
                shutil.rmtree(path.parent, ignore_errors=True)
                continue
            result.add(identity)
    return result


def split_pending(cells, completed, domain, slots):
    pending = [c for c in cells if cell_identity(c, domain) not in completed]
    if not completed.issubset({cell_identity(c, domain) for c in cells}):
        raise ValueError('Unexpected retained training/evaluation cell')
    return {slot: pending[i::len(slots)] for i, slot in enumerate(slots)}


def _maybe_dispatch_prescore(pool, base, roots, policy, config, deployment, plan, idle_slots,
                             prescore_jobs, prescore_dispatched_ids):
    """Opportunistically score already-completed episodes on idle GPU slots during sampling."""
    if base.name != 'training' or not plan or float(plan.get('distillation_coef', 1.0)) <= 0.0 or not idle_slots:
        return
    try:
        from agenticroborl.trainer.mopd.data import digest, load_config, select_training_rows
        from agenticroborl.trainer.mopd.score import check_processors
        sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'runner'))
        from cells import classify_failure
        cfg = load_config(config)
        sampling_code = Path(deployment.get('sampling_code', Path(__file__).resolve().parents[3]))
        sampling_commit = deployment.get('sampling_commit', deployment['commit'])
        per_node = int(deployment.get('gpus_per_node', 4))
        nodes = deployment['sampling_nodes']
        update_dir = base.parent / 'update'
        scores_dir = update_dir / 'teacher_scores'
        scores_dir.mkdir(parents=True, exist_ok=True)
        existing_scores = set(os.listdir(scores_dir))
        tpe = int(plan.get('turns_per_episode', 16))
        dps = bool(plan.get('drop_post_success', True))
        avail_slots = list(idle_slots)
        for dom in ('libero_pro', 'robocasa'):
            if not avail_slots or not roots.get(dom) or not Path(roots[dom]).is_dir():
                continue
            try:
                raw_dom_rows, _ = build_samples({dom: roots[dom]}, policy, classify_failure)
            except Exception:
                continue
            if not raw_dom_rows:
                continue
            dom_rows = select_training_rows(raw_dom_rows, turns_per_episode=tpe, drop_post_success=dps, seed=3407)
            unscored = [r for r in dom_rows
                        if f"{r['sample_id']}.json" not in existing_scores
                        and r['sample_id'] not in prescore_dispatched_ids]
            if len(unscored) < 8:
                continue
            teacher = cfg['teachers'][dom]
            check_processors(cfg['student_model'], teacher)
            manifest_path = scores_dir / f'{dom}.teacher.json'
            if manifest_path.exists():
                try:
                    if json.loads(manifest_path.read_text()).get('teacher_model') != teacher:
                        continue
                except Exception:
                    continue
            else:
                atomic_json(manifest_path, {'teacher_model': teacher,
                                            'teacher_model_sha256': digest(Path(teacher) / 'model.safetensors')})
            n_use = min(len(avail_slots), max(1, len(unscored) // 16))
            chosen_slots = avail_slots[:n_use]
            avail_slots = avail_slots[n_use:]
            ts_id = time.time_ns()
            for idx_s, islot in enumerate(chosen_slots):
                part_rows = unscored[idx_s::len(chosen_slots)][:64]
                if not part_rows:
                    continue
                for r in part_rows:
                    prescore_dispatched_ids.add(r['sample_id'])
                p_samples = update_dir / f'prescore_{dom}_s{islot:02d}_{ts_id}.jsonl'
                p_samples.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in part_rows))
                pjob_id = f'{base.parent.name}_prescore_{dom}_{islot:02d}_{ts_id}'
                s_env = dict(deployment.get('environment') or {})
                s_env['CUDA_VISIBLE_DEVICES'] = str(islot % per_node)
                s_env['PYTHONPATH'] = deployment['verl_src'] + ':' + str(sampling_code)
                scmd = [deployment['inference_python'], str(sampling_code / 'agenticroborl/trainer/mopd/score.py'),
                        '--config', str(config), '--samples', str(p_samples), '--domain', dom,
                        '--out-dir', str(scores_dir), '--tensor-parallel', '1', '--max-model-len', '262144',
                        '--lock-tag', f'prescore_s{islot:02d}_{ts_id}']
                pjob = {'id': pjob_id, 'kind': 'prescore', 'slot': islot,
                        'pod': nodes[islot // per_node], 'commit': sampling_commit,
                        'command': scmd, 'env': s_env, 'output': str(scores_dir), 'timeout': 1800}
                atomic_json(pool / 'requests' / f'{pjob_id}.json', pjob)
                prescore_jobs.append(pjob)
    except Exception:
        pass


def dispatch(root, base, cells_by_domain, policy, config, deployment, status, *, plan=None):
    from agenticroborl.trainer.mopd.multi_round import immutable_json
    pool = Path(deployment['sampling_pool'])
    sampling_code = Path(deployment.get('sampling_code', Path(__file__).resolve().parents[3]))
    sampling_commit = deployment.get('sampling_commit', deployment['commit'])
    roots = {domain: base / domain for domain in cells_by_domain}
    # One sampling slot per GPU. gpus_per_node comes from deployment so a node with more than the
    # original four cards is used in full; the first half of each node's cards take LIBERO and the
    # second half RoboCasa, which keeps a round's two domains on the same machines as before.
    per_node = int(deployment.get('gpus_per_node', 4))
    if per_node < 2 or per_node % 2:
        raise ValueError('gpus_per_node must be an even number of at least 2')
    n_slots = per_node * len(deployment['sampling_nodes'])
    manifest = base / 'distributed_jobs.json'
    if not manifest.exists():
        jobs = []
        for domain, cells in cells_by_domain.items():
            completed = completed_cells(roots[domain], domain, policy, evaluation=(base.name == 'evaluation'))
            slots = [s for s in range(n_slots) if (s % per_node < per_node // 2) == (domain == 'libero_pro')]
            for slot, part in split_pending(cells, completed, domain, slots).items():
                if not part:
                    continue
                job_id = f'{base.parent.name}_{base.name}_{slot:02d}'
                cell_file = base / f'pool_cells_{slot:02d}.json'
                immutable_json(cell_file, part)
                output = roots[domain] / f'pool_slot_{slot:02d}'
                local = episode_scratch(deployment) / job_id
                cmd = [deployment.get('train_python', sys.executable), str(sampling_code / 'agenticroborl/trainer/mopd/robot_rollout.py'),
                       '--config', str(config), '--domain', domain, '--gpu', str(slot % per_node),
                       '--cells', str(cell_file), '--output', str(local), '--persist-output', str(output),
                       '--policy-version', policy, '--planner-python', deployment['inference_python'],
                       '--robot-python', deployment[domain + '_python'],
                       '--robot-code', str(deployment.get('libero_code') or os.environ.get('RPENT_DIR') or sampling_code) if domain == 'libero_pro' else deployment['robocasa_code'],
                       '--max-turns', '100', '--episode-timeout', '7200', '--resume-output', '--execute']
                ep_per_gpu = int(deployment.get(f'{domain}_episodes_per_gpu', deployment.get('episodes_per_gpu', 1)))
                if ep_per_gpu > 1:
                    cmd.extend(['--episodes-per-gpu', str(ep_per_gpu)])
                if base.name == 'evaluation':
                    cmd.append('--evaluation')
                jobs.append({'id': job_id, 'slot': slot, 'pod': deployment['sampling_nodes'][slot // per_node],
                             'commit': sampling_commit, 'command': cmd, 'output': str(output),
                             'env': dict(deployment.get('environment') or {}),
                             'timeout': 3600 + len(part) * 7260})
        immutable_json(manifest, jobs)
    jobs = json.loads(manifest.read_text())
    for job in jobs:
        if job['commit'] != sampling_commit or job['pod'] != deployment['sampling_nodes'][job['slot'] // per_node]:
            raise ValueError('Existing pool assignment changed; reconcile before reissuing')
        immutable_json(pool / 'requests' / f"{job['id']}.json", job)
    assist_jobs = []
    assisted_slots = set()
    for req_path in sorted((pool / 'requests').glob(f'{base.parent.name}_{base.name}_*_assist_*.json')):
        try:
            ajob = json.loads(req_path.read_text())
        except Exception:
            continue
        aslot = ajob.get('slot', -1)
        a_res = pool / 'results' / req_path.name
        if (not 0 <= aslot < n_slots or ajob.get('commit') != sampling_commit
                or ajob.get('pod') != deployment['sampling_nodes'][aslot // per_node]):
            req_path.unlink(missing_ok=True)
            a_res.unlink(missing_ok=True)
            continue
        if a_res.exists():
            try:
                a_val = read_status(a_res)
            except Exception:
                a_val = {}
            if a_val.get('status') in ('running', 'failed'):
                hb_path = pool / 'workers' / f"slot_{aslot:02d}.json"
                hb = read_status(hb_path, attempts=5, delay=0.2) if hb_path.exists() else {}
                hb_stale = (time.time() - hb.get('updated_unix', 0) > 180)
                if a_val.get('status') == 'failed' or hb_stale or hb.get('stage') == 'idle' or hb.get('job') != ajob['id']:
                    a_res.unlink(missing_ok=True)
        assist_jobs.append(ajob)
        assisted_slots.add(aslot)
    prescore_jobs = []
    prescore_dispatched_ids = set()
    last_prescore_ts = 0.0
    deadline = time.monotonic() + max([j['timeout'] for j in jobs] or [0]) + 600
    while True:
        finished = 0
        finished_slots = set(range(n_slots)) - {job['slot'] for job in jobs}
        unfinished_doms = set()
        _unfinished_per_dom = {}
        for job in jobs:
            j_dom = 'libero_pro' if (job['slot'] % per_node < per_node // 2) else 'robocasa'
            result = pool / 'results' / f"{job['id']}.json"
            value = read_status(result) if result.exists() else {}
            if value.get('status') == 'failed':
                raise RuntimeError(f"Pool job failed without retry: {job['id']}: {value.get('error')}")
            if value.get('status') == 'complete':
                if value.get('job') != job:
                    raise ValueError('Pool result job mismatch')
                finished += 1
                finished_slots.add(job['slot'])
                continue
            unfinished_doms.add(j_dom)
            _unfinished_per_dom[j_dom] = _unfinished_per_dom.get(j_dom, 0) + 1
            heartbeat = pool / 'workers' / f"slot_{job['slot']:02d}.json"
            # A heartbeat is rewritten every few seconds by its worker, so it is the file most
            # likely to be read while a shared filesystem still holds a partial page. It is a liveness hint, not
            # data we compute with, so give it a full minute before treating it as unreadable.
            if time.time() - read_status(heartbeat, attempts=120, delay=0.5)['updated_unix'] > 180:
                raise RuntimeError(f"Sampling slot unavailable: {job['slot']}; inspect current pod and recover")
        active_assist = 0
        active_assist_slots = set()
        for ajob in assist_jobs:
            a_res = pool / 'results' / f"{ajob['id']}.json"
            a_val = read_status(a_res) if a_res.exists() else {}
            if a_val.get('status') not in ('complete', 'failed'):
                active_assist += 1
                active_assist_slots.add(ajob['slot'])
                heartbeat = pool / 'workers' / f"slot_{ajob['slot']:02d}.json"
                if time.time() - read_status(heartbeat, attempts=120, delay=0.5)['updated_unix'] > 180:
                    raise RuntimeError(f"Assist slot unavailable: {ajob['slot']}; inspect current pod and recover")
        active_prescore_slots = set()
        _prescore_done_states = ('complete', 'failed', 'cancelled', 'prescore_failed')
        for pjob in list(prescore_jobs):
            p_res = pool / 'results' / f"{pjob['id']}.json"
            p_val = read_status(p_res) if p_res.exists() else {}
            if p_val.get('status') not in _prescore_done_states:
                active_prescore_slots.add(pjob['slot'])
        # Dynamic cross-domain / straggler work-stealing: dispatch non-overlapping tail slices of
        # remaining unstarted cells to slots that already finished their own quota.
        # Every unfinished domain can receive idle slots up to its stealable unstarted cell count.
        # Ordering by fewest unfinished jobs first prevents starving the domain closest to completion
        # while letting the remaining domain absorb any leftover idle slots.
        _idle_pool = sorted(finished_slots - assisted_slots - active_prescore_slots)
        for dom in sorted(unfinished_doms, key=lambda d: _unfinished_per_dom.get(d, 0)):
            if not _idle_pool:
                break
            dom_cells = cells_by_domain[dom]
            done_ids = completed_cells(roots[dom], dom, policy, evaluation=(base.name == 'evaluation'))
            assigned_assist_ids = set()
            for af in base.glob(f'pool_cells_*_assist_{dom}.json'):
                try:
                    for ac in json.loads(af.read_text()):
                        assigned_assist_ids.add(cell_identity(ac, dom))
                except Exception:
                    pass
            from agenticroborl.trainer.mopd.sampling import episode_name
            in_progress_names = set()
            # Same tree, same race as in completed_cells: collect the paths first so a rename cannot
            # kill the iteration half way, and treat a failed collection as "no status files this pass".
            try:
                _status_files = list(roots[dom].glob('pool_slot_*/rollout_status.json'))
            except OSError:
                _status_files = []
            for st_f in _status_files:
                try:
                    st_d = json.loads(st_f.read_text())
                    if time.time() - float(st_d.get('updated_unix', 0)) < 300:
                        in_progress_names.update(st_d.get('active_episodes') or [])
                        if st_d.get('episode'):
                            in_progress_names.add(st_d['episode'])
                except Exception:
                    pass
            ep_per_gpu = int(deployment.get(f'{dom}_episodes_per_gpu', deployment.get('episodes_per_gpu', 1)))
            for job in jobs:
                j_dom = 'libero_pro' if (job['slot'] % per_node < per_node // 2) else 'robocasa'
                if j_dom == dom and job['slot'] not in finished_slots:
                    cf = base / f"pool_cells_{job['slot']:02d}.json"
                    if cf.is_file():
                        try:
                            j_cells = [c for c in json.loads(cf.read_text())
                                       if cell_identity(c, dom) not in done_ids]
                            for jc in j_cells[:max(1, ep_per_gpu)]:
                                in_progress_names.add(_cell_episode_key(jc, dom))
                        except Exception:
                            pass
            rem_cells = [c for c in reversed(dom_cells)
                         if cell_identity(c, dom) not in done_ids
                         and cell_identity(c, dom) not in assigned_assist_ids
                         and _cell_episode_key(c, dom) not in in_progress_names]
            if len(rem_cells) >= 1:
                idle_slots = _idle_pool[:len(rem_cells)]
                _idle_pool = _idle_pool[len(idle_slots):]
                for idx_s, islot in enumerate(idle_slots):
                    acell_file = base / f'pool_cells_{islot:02d}_assist_{dom}.json'
                    if acell_file.is_file():
                        part = json.loads(acell_file.read_text())
                    else:
                        part = rem_cells[idx_s::len(idle_slots)]
                        if not part:
                            continue
                        atomic_json(acell_file, part)
                    assisted_slots.add(islot)
                    active_assist_slots.add(islot)
                    ajob_id = f'{base.parent.name}_{base.name}_{islot:02d}_assist_{dom}'
                    aoutput = roots[dom] / f'pool_slot_{islot:02d}'
                    (aoutput / 'rollout_status.json').unlink(missing_ok=True)
                    alocal = episode_scratch(deployment) / ajob_id
                    acmd = [deployment.get('train_python', sys.executable), str(sampling_code / 'agenticroborl/trainer/mopd/robot_rollout.py'),
                            '--config', str(config), '--domain', dom, '--gpu', str(islot % per_node),
                            '--cells', str(acell_file), '--output', str(alocal), '--persist-output', str(aoutput),
                            '--policy-version', policy, '--planner-python', deployment['inference_python'],
                            '--robot-python', deployment[dom + '_python'],
                            '--robot-code', str(deployment.get('libero_code') or os.environ.get('RPENT_DIR') or sampling_code) if dom == 'libero_pro' else deployment['robocasa_code'],
                            '--max-turns', '100', '--episode-timeout', '7200', '--resume-output', '--execute']
                    if ep_per_gpu > 1:
                        acmd.extend(['--episodes-per-gpu', str(ep_per_gpu)])
                    if base.name == 'evaluation':
                        acmd.append('--evaluation')
                    ajob = {'id': ajob_id, 'slot': islot, 'pod': deployment['sampling_nodes'][islot // per_node],
                            'commit': sampling_commit, 'command': acmd, 'output': str(aoutput),
                            'env': dict(deployment.get('environment') or {}),
                            'timeout': 3600 + len(part) * 7260}
                    atomic_json(pool / 'requests' / f"{ajob_id}.json", ajob)
                    assist_jobs.append(ajob)
        # Async teacher pre-scoring on slots that have finished both their own sampling and any assist work
        idle_for_score = sorted(finished_slots - active_assist_slots - active_prescore_slots)
        if idle_for_score and (finished < len(jobs) or active_assist > 0) and (time.monotonic() - last_prescore_ts >= 30.0):
            last_prescore_ts = time.monotonic()
            _maybe_dispatch_prescore(pool, base, roots, policy, config, deployment, plan,
                                     idle_for_score, prescore_jobs, prescore_dispatched_ids)
        status('evaluating' if base.name == 'evaluation' else 'sampling',
               pool_jobs_complete=finished, pool_jobs_total=len(jobs),
               assist_jobs_active=active_assist, prescore_jobs_active=len(active_prescore_slots),
               progress_root=str(base))
        if finished == len(jobs) and active_assist == 0:
            break
        if finished == len(jobs) and all(
                completed_cells(roots[d], d, policy, evaluation=(base.name == 'evaluation')) == {cell_identity(c, d) for c in cs}
                for d, cs in cells_by_domain.items()):
            break
        if time.monotonic() > deadline:
            raise TimeoutError('Distributed sampling deadline')
        time.sleep(10)
    # Clean up any unstarted prescore requests and signal running prescore jobs to yield immediately.
    # Write the cancel marker BEFORE unlinking the request file so a worker that just globbed the
    # request sees cancel_file/missing-request with zero race window.
    _prescore_done_states = ('complete', 'failed', 'cancelled', 'prescore_failed')
    cancel_dir = pool / 'cancel'
    for pjob in prescore_jobs:
        p_req = pool / 'requests' / f"{pjob['id']}.json"
        p_res = pool / 'results' / f"{pjob['id']}.json"
        p_st = None
        if p_res.exists():
            try:
                p_st = read_status(p_res, attempts=3, delay=0.1).get('status')
            except Exception:
                p_st = None
        if p_st not in _prescore_done_states:
            try:
                cancel_dir.mkdir(parents=True, exist_ok=True)
                (cancel_dir / f"{pjob['id']}.cancel").write_text('cancel\n')
            except OSError:
                pass
        p_req.unlink(missing_ok=True)
    for _ in range(15):
        if not any((pool / 'results' / f"{pj['id']}.json").exists()
                   and read_status(pool / 'results' / f"{pj['id']}.json", attempts=3, delay=0.1).get('status') not in _prescore_done_states
                   for pj in prescore_jobs):
            break
        time.sleep(2)
    for pjob in prescore_jobs:
        p_res = pool / 'results' / f"{pjob['id']}.json"
        if not p_res.exists() or read_status(p_res, attempts=2, delay=0.05).get('status') in _prescore_done_states:
            (cancel_dir / f"{pjob['id']}.cancel").unlink(missing_ok=True)
    for domain, cells in cells_by_domain.items():
        if completed_cells(roots[domain], domain, policy, evaluation=(base.name == 'evaluation')) != {cell_identity(c, domain) for c in cells}:
            raise ValueError('Distributed completion does not match the exact task/seed plan')
    return roots


def run_pool_jobs(pool, jobs, per_node, sampling_nodes, sampling_commit, status, stage_name, **status_kw):
    from agenticroborl.trainer.mopd.multi_round import immutable_json
    pool = Path(pool)
    for job in jobs:
        if job['commit'] != sampling_commit or job['pod'] != sampling_nodes[job['slot'] // per_node]:
            raise ValueError('Pool stage assignment mismatch')
        immutable_json(pool / 'requests' / f"{job['id']}.json", job)
    deadline = time.monotonic() + max([j['timeout'] for j in jobs] or [0]) + 600
    while True:
        finished = 0
        for job in jobs:
            result = pool / 'results' / f"{job['id']}.json"
            value = read_status(result) if result.exists() else {}
            if value.get('status') == 'failed':
                raise RuntimeError(f"Pool job failed without retry: {job['id']}: {value.get('error')}")
            if value.get('status') == 'complete':
                if value.get('job') != job:
                    raise ValueError('Pool result job mismatch')
                finished += 1
                continue
            heartbeat = pool / 'workers' / f"slot_{job['slot']:02d}.json"
            if time.time() - read_status(heartbeat, attempts=120, delay=0.5)['updated_unix'] > 180:
                raise RuntimeError(f"Pool slot unavailable: {job['slot']}; inspect current pod and recover")
        status(stage_name, pool_jobs_complete=finished, pool_jobs_total=len(jobs), **status_kw)
        if finished == len(jobs):
            break
        if time.monotonic() > deadline:
            raise TimeoutError(f'Distributed {stage_name} deadline')
        time.sleep(5)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pool', type=Path, required=True)
    p.add_argument('--slot', type=int, required=True)
    p.add_argument('--pod', required=True)
    p.add_argument('--commit', required=True)
    p.add_argument('--job-code', type=Path, help='Pinned sampler checkout; supervisor may be repaired independently')
    a = p.parse_args()
    # Sanity bound on worker slot index (pod identity below is the primary node guard).
    if not 0 <= a.slot < 256 or os.environ.get('MOPD_NODE_ID') != a.pod:
        p.error('Wrong allocated pod or slot')
    code = Path(__file__).resolve().parents[3]
    job_code = a.job_code or code
    supervisor_commit = subprocess.check_output(['git','rev-parse','HEAD'],cwd=code,text=True).strip()
    if subprocess.check_output(['git','rev-parse','HEAD'],cwd=job_code,text=True).strip() != a.commit:
        raise ValueError('Unverified worker source')
    local = Path(os.environ.get('MOPD_POOL_LOCAL_ROOT', str(Path.home() / 'mopd_continue/pool_workers'))) / f'slot_{a.slot:02d}'
    local.mkdir(parents=True, exist_ok=True)
    lock = (local / 'worker.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    logs = local / str(time.time_ns()); logs.mkdir()
    manager = Processes(logs)
    active = None
    def heartbeat(stage, job=None):
        atomic_json(a.pool / 'workers' / f'slot_{a.slot:02d}.json',
                    {'stage': stage, 'slot': a.slot, 'pod': a.pod, 'pid': os.getpid(),
                     'commit': a.commit, 'supervisor_commit': supervisor_commit,
                     'job': job, 'updated_unix': time.time()})
    def interrupted(sig, frame):
        raise InterruptedError(f'Signal {sig}')
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    # A marker already present when the worker starts was left by an earlier run on this pool.
    run_complete = a.pool / RUN_COMPLETE
    earlier_run = read_status(run_complete) if run_complete.exists() else None
    try:
        while True:
            heartbeat('idle')
            if run_complete.exists() and read_status(run_complete) != earlier_run:
                break
            # Legacy layout: the plan's output is <pool>/../runs.
            controller = a.pool.parent / 'runs/status.json'
            if controller.exists() and read_status(controller).get('stage') == 'budget_complete_review_metrics':
                break
            for request in sorted((a.pool / 'requests').glob('*.json')):
                try:
                    job = json.loads(request.read_text())
                except (FileNotFoundError, json.JSONDecodeError, OSError):
                    continue
                if job.get('slot') != a.slot:
                    continue
                result = a.pool / 'results' / request.name
                if result.exists():
                    # Never guess that a prior running/failed job is safe to restart.
                    continue
                is_prescore = (job.get('kind') == 'prescore')
                cancel_file = a.pool / 'cancel' / f"{job['id']}.cancel"
                if is_prescore and (cancel_file.exists() or not request.exists()):
                    continue
                if job['pod'] != a.pod or job['commit'] != a.commit:
                    if is_prescore:
                        continue
                    raise ValueError('Job ownership/runtime mismatch')
                active = job
                atomic_json(result, {'status':'running','job':job,'pid':os.getpid(),'started':time.time()})
                job_env = os.environ.copy()
                if job.get('env'):
                    job_env.update(job['env'])
                for k in ('NCCL_SOCKET_IFNAME', 'GLOO_SOCKET_IFNAME'):
                    if k in job_env and not Path(f"/sys/class/net/{job_env[k]}").exists() and Path("/sys/class/net/eth0").exists():
                        sys.stderr.write(f"[mopd_pool] {k}={job_env[k]!r} missing; falling back to eth0\n")
                        job_env[k] = 'eth0'
                try:
                    child = manager.start(job['id'], job['command'], job_env, code)
                    deadline = time.monotonic() + job['timeout']
                    cancelled = False
                    while child.poll() is None:
                        heartbeat(job.get('kind', 'sampling'), job['id'])
                        if is_prescore and (cancel_file.exists() or not request.exists()):
                            cancelled = True
                            break
                        if time.monotonic() > deadline:
                            raise TimeoutError(job['id'])
                        time.sleep(5)
                    if cancelled:
                        manager.close(grace=5)
                        manager.children.clear()
                        atomic_json(result, {'status':'cancelled','job':job,'finished':time.time()})
                        cancel_file.unlink(missing_ok=True)
                        active = None
                        continue
                    if child.returncode:
                        raise RuntimeError(f"Sampler exited {child.returncode}: {job['id']}")
                    if job.get('kind', 'sampling') == 'sampling':
                        record = json.loads((Path(job['output']) / 'rollout_status.json').read_text())
                        if record['status'] != 'complete':
                            raise ValueError('Sampler returned without durable completion')
                    atomic_json(result, {'status':'complete','job':job,'finished':time.time()})
                    if is_prescore:
                        cancel_file.unlink(missing_ok=True)
                    manager.children.clear()  # Finished sampler already closed its owned services.
                    active = None
                except BaseException as j_exc:
                    if is_prescore and not isinstance(j_exc, InterruptedError):
                        manager.close(grace=5)
                        manager.children.clear()
                        atomic_json(result, {'status':'prescore_failed','job':job,'error':repr(j_exc)})
                        cancel_file.unlink(missing_ok=True)
                        active = None
                        continue
                    raise
            time.sleep(5)
    except BaseException as exc:
        if active:
            atomic_json(a.pool / 'results' / f"{active['id']}.json", {'status':'failed','job':active,'error':repr(exc)})
        heartbeat('failed', str(exc))
        raise
    finally:
        manager.close(grace=30)
    heartbeat('finished')


if __name__ == '__main__':
    main()
