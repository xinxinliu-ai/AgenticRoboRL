# Reinforcement Learning

## How one RL round works

```
rollout   the harness runs episodes; every model call goes through agenticroborl/rollout/proxy.py, which forces plain temperature-1
          sampling (agenticroborl/rollout/sampling.py) and stores prompt token ids, output token ids and their log-probabilities
            -> <episode dir>/rl_turns/turn_NNN.json.gz
build     agenticroborl/trainer/rl/build_round.py + an adapter: which episodes belong to one group (same task, same initial state), which
          succeeded, which are infrastructure failures; leave-one-out advantages inside a group; up to 16 sampled model
          calls per episode, each weighted 1/k -> samples.jsonl
train     agenticroborl/trainer/train_verl.py: dual-clip PPO with truncated importance sampling on verl's FSDP2 engine; re-renders each
          recorded prompt with the student's chat template and checks it is token-identical to what the server saw
```

The controller (`agenticroborl/trainer/rl/local.py` or `agenticroborl/trainer/rl/multi_node.py`) runs the `train.cmd` of the harness config after each
build. From the second round on it passes `--resume <previous weights>`, so a run keeps the optimizer state of the
trainer that started it: finish a run that is already in progress with the trainer it started with.

## Settings of the paper's runs

| | RPent / LIBERO-PRO | CaP-X / LIBERO-PRO |
|---|---|---|
| start | SFT checkpoint (step 563) | SFT checkpoint (step 37) |
| groups per round x episodes per group | 64 x 6 | 64 x 6 |
| task pool | tasks with a success rate in [0.1, 0.9] on an 800-episode evaluation (initial states 1-10), rebuilt by hand every 3 rounds (see below) | not recorded |
| how a round's groups are spread | the same number per suite (`group_alloc: suite` in the harness config, `--group-alloc` to override) | not recorded; the harness spreads them per task |
| turns per episode in the samples | 16 | 16 |
| sample exclusions | `--max-output-tokens 20000 --max-total-tokens 160000 --drop-post-success` (from the 6th round) | none |
| learning rate, global batch | 1e-6, 128 | 1e-6, 128 |
| PPO | eps 0.2 / 0.28, dual clip 3.0, truncated IS cap 2.0, no KL, no entropy bonus | same |

The harness configs in this branch use these settings with `agenticroborl/trainer/train_verl.py`.

### The RPent task pool: rebuilt by hand every 3 rounds

The controller reads one evaluation report (`--pool-report`) each time it starts and trains on the tasks whose success
rate in it lies in [`--rate-lo`, `--rate-hi`]. The pool is not stored in `state.json`, so a run that is started again
in the same `--run-dir` uses the report given on that start. The paper's 6-round RPent checkpoint was trained this way:

1. Rounds 0-2: the pool came from the 800-episode evaluation of the SFT checkpoint (step 563) on initial states 1-10.
2. After round 2 the run was stopped at the round boundary, v003 was evaluated the same way (800 episodes), and the
   controller was started again with that report: 52 tasks for rounds 3-5.
3. v006 (after round 5) is the checkpoint the paper reports. Both pools used `--group-alloc suite`.

Later rounds of the same line (not part of the paper's checkpoint) rebuilt the pool from the v006 evaluation (47 tasks)
and switched to `--group-alloc task`, because with suite allocation a suite with one eligible task gave that task all
8 of the suite's groups.

With the controllers of this branch (one controller per GPU for the evaluation, `--shard I/N`; see
[Evaluation](evaluation.md)):

```bash
H=harnesses/rpent_libero/harness.yaml
# pool for rounds 0-2: evaluate the start checkpoint on initial states 1-10, then merge the shards
python -m agenticroborl.trainer.rl.local eval --config $H --run-dir runs/x/eval_g0 --weights <sft ckpt> --tag v000 \
       --init-key eval_init_ids --shard 0/8 --var finish_rule_args= ...   # one per shard; this run's evaluations had no wrap-up rule
python -m agenticroborl.trainer.rl.local merge --tag v000 --out runs/x/pool_v000.json runs/x/eval_g*/eval/v000/report.json
python -m agenticroborl.trainer.rl.local train --config $H --run-dir runs/x --weights <sft ckpt> \
       --rounds 3 --groups 64 --pool-report runs/x/pool_v000.json ...
# pool for rounds 3-5: the same evaluation of runs/x/weights/v003, then continue the run in the same --run-dir
python -m agenticroborl.trainer.rl.local merge --tag v003 --out runs/x/pool_v003.json runs/x/eval_v003_g*/eval/v003/report.json
python -m agenticroborl.trainer.rl.local train --config $H --run-dir runs/x \
       --rounds 6 --groups 64 --pool-report runs/x/pool_v003.json ...
```

`--rounds` is the total number of rounds of the run, so the second start trains rounds 3-5. Leave `--weights` out (or
give the same start weights) when continuing. The paper's evaluations counted every one of the 800 episodes: an episode
that failed for an infrastructure reason was run again (see [Evaluation](evaluation.md)), so every task's rate is over
its 10 initial states.

## The paper's trainer and this one

Every training result in the paper was produced with `rl/train_rl.py`, a plain PyTorch FSDP2 trainer. It is kept on
branch [`v0.1`](https://github.com/xinxinliu-ai/AgenticRoboRL/tree/v0.1),
whose harness configs hold the paper's exact commands. To reproduce the paper's numbers, use that branch.

This branch trains with `agenticroborl/trainer/train_verl.py`. With its default `--loss_norm turn` it optimises the same objective
(each sample weighted 1/k, the step's loss divided by the sum of its weights). We re-ran four RL rounds of RPent on
LIBERO-PRO with it, and the success rates stayed within the run-to-run spread of one evaluation of the paper's run.
That run used a slightly different configuration, and it predates a later fix to the lm_head gradient on several GPUs.
CaP-X has not been trained with `agenticroborl/trainer/train_verl.py`.

| | `rl/train_rl.py` (paper) | `agenticroborl/trainer/train_verl.py` (this branch) |
|---|---|---|
| samples per GPU in a step | `--plan balanced` evens the tokens per GPU (used for CaP-X) | in order (stride) |
| output head | `--ce_chunk N`: log-probabilities N positions at a time | verl's chunked fused head |
| prompt that does not re-render to the server's tokens | weight 0 | weight 0 (`--gate_a_rerender auto`; with `--mopd_config` it first tries images before text once more, as the MOPD trainer did) |
| non-finite loss or gradient norm | stops the run before the update | no check of its own |
| lm_head update much larger than expected | not checked | stops the run |
| NCCL timeout | 600 s (`RL_NCCL_TIMEOUT_S`) | 300 s (`MOPD_NCCL_TIMEOUT_S`) |

### CaP-X: load per GPU

The paper's CaP-X runs gave each GPU a similar number of tokens per step (`--plan balanced`), because CaP-X samples
vary a lot in length. `agenticroborl/trainer/train_verl.py` hands out a step's samples in order. The gradient is the same either way, but
one GPU can get several long samples, so a step can be slower or run out of memory. If it does, train on more GPUs so
that each GPU holds fewer samples per step.

## Next steps

- Evaluate the trained checkpoints: [Evaluation](evaluation.md)
- Train one planner across several harnesses: [Robo-MOPD](mopd.md)
