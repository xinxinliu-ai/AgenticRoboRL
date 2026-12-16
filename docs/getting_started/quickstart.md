# Quick Start

The same controller runs the toy harness on a laptop, a real harness on one machine, and a real harness on several
machines. Install first: [Installation](installation.md).

## Without a GPU

`harnesses/minimal/` is a toy harness with a fake model server and a fake trainer, so the whole loop runs on a laptop:

```bash
pip install pyyaml fastapi uvicorn httpx requests pytest
python -m agenticroborl.trainer.rl.local train --config harnesses/minimal/harness.yaml --run-dir /tmp/minimal_run --weights w0 --rounds 2 --groups 6
python -m pytest -q tests
```

## One machine

```bash
# validate a checkpoint on the validation inits (one controller per GPU; --shard splits the tasks)
python -m agenticroborl.trainer.rl.local eval --config harnesses/capx_libero/harness.yaml --run-dir runs/capx/g0 --weights <ckpt> --tag val_v000 \
       --init-key val_init_ids --shard 0/8 --var gpu=0 --var model_port=18110 --var proxy_port=18210
python -m agenticroborl.trainer.rl.local merge-eval --out runs/capx/val_v000.json --tag val_v000 runs/capx/g*/eval/val_v000/report.json

# train: tasks whose success rate on the validation inits lies in [0.1, 0.9] form the pool
python -m agenticroborl.trainer.rl.local train --config harnesses/capx_libero/harness.yaml --run-dir runs/capx/train --weights <ckpt> \
       --rounds 15 --groups 64 --pool-report runs/capx/val_v000.json --var gpu=0 --var model_port=18110 --var proxy_port=18210
```

The run directory holds `state.json`; starting the same command again resumes. `touch <run dir>/STOP` stops between
episodes.

## Several machines

`agenticroborl/trainer/rl/multi_node.py` spreads the episodes of a round (or of an evaluation) over machines that share one directory,
one worker per GPU, and runs the training on one of them. Machines are reached through a command template (ssh by
default), so nothing in it depends on a particular cluster; copy `agenticroborl/configs/cluster.example.yaml` and fill in your hosts.

```bash
python -m agenticroborl.trainer.rl.multi_node eval  --cluster cluster.yaml --config harnesses/rpent_libero/harness.yaml \
       --run-dir /shared/runs/rpent --weights /shared/ckpt/sft --tag val_v000 --init-key val_init_ids
python -m agenticroborl.trainer.rl.multi_node train --cluster cluster.yaml --config harnesses/rpent_libero/harness.yaml \
       --run-dir /shared/runs/rpent --weights /shared/ckpt/sft --rounds 6 --groups 64 --pool-report /shared/runs/rpent/eval/val_v000/report.json
```

A worker claims episodes with an exclusive file create in the shared directory (up to `episodes_parallel` at a time,
sharing one model server) and beats by creating new numbered files. If a worker stops beating for `lease_s`, the
controller hands its episodes out again, into a new directory, so a late writer can never mix into the new run. The
shared directory must support exclusive create and atomic rename; file modification times are never used (they are
not updated on some network file systems, e.g. HDFS mounted through FUSE). The module docstring
describes every file it uses.

## Next steps

- How training works and the paper's settings: [Supervised Fine-Tuning](../sft.md), [Reinforcement Learning](../rl.md)
- Evaluate a checkpoint: [Evaluation](../evaluation.md)
