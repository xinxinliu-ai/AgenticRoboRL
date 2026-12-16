# Robo-MOPD — Multi-Teacher On-Policy Distillation for Robot Manipulation Planners

Robo-MOPD consolidates frozen domain-specialist vision-language robot planners into a
single generalist planner across distinct robot harnesses without prior task logs or
test-time routing. At each online round, the current student rolls out closed-loop
episodes across robot manipulation domains, each retained planning turn is routed
exclusively to the frozen specialist for that domain to evaluate token log-probabilities
on the student's own trajectory, and the student is updated via clipped policy-gradient
reverse-KL distillation in `verl`.

```text
student rolls out closed-loop groups (32 groups x 6 attempts per domain)
  -> drop all-success groups; retain mixed and all-failure groups for specialist supervision
  -> trim post-completion turns and subsample up to L=16 turns in chronological order
  -> route each domain's turns exclusively to its frozen specialist for token logprobs
  -> clipped reverse-KL policy gradient with 1 / (|D| * |E_d| * T_e) normalization
  -> export updated student checkpoint and resample on-policy in the next round
```

Two manipulation domains are wired in this repository: `libero_pro` (tabletop Franka
arm with $\pi_{0.5}$ VLA tools) and `robocasa` (mobile kitchen manipulator with RLDX-1
VLA tools). Each turn is scored only by its native domain specialist; specialist
distributions are never averaged across incompatible harnesses.

## Reproducing Table 1 (Methods & Baselines)

All consolidation methods share the same Stage-1 initialization ($\pi_{\theta_0}$), 78-task active pool
(48 LIBERO-PRO + 30 RoboCasa365), 3,072-episode rollout budget (8 rounds $\times$ 2 domains $\times$
32 groups $\times$ 6 attempts), and $L=16$ chronological turn subsampling:

| Method (Table 1) | Entrypoint / Config | How to Run |
| --- | --- | --- |
| **Shared SFT ($\pi_{\theta_0}$)** | `agenticroborl/trainer/sft/mopd/` (`build_mix_index.py` + `train_fsdp.py`) | Stage-1 pooled dual-domain SFT initialization (LIBERO-PRO + RoboCasa; see [Supervised Fine-Tuning](sft.md)) |
| **Domain Specialists ($2 \times 9\text{B}$)** | `agenticroborl/trainer/sft/{rpent,mopd}/` + `agenticroborl/trainer/train_verl.py` | Single-domain SFT (LIBERO-PRO via `rpent/`, RoboCasa via `mopd/train_fsdp.py`) + online RL per domain (`--samples ...` without `--mopd_config`) |
| **Weight Averaging** | `baselines/mopd/weight_averaging.py` | `python baselines/mopd/weight_averaging.py --checkpoints <lp_ckpt> <rc_ckpt> --output <out>` |
| **Task Arithmetic ($\alpha=1.0$)** | `baselines/mopd/weight_averaging.py` | `python baselines/mopd/weight_averaging.py --base <Qwen3.5-9B base checkpoint> --checkpoints <lp_ckpt> <rc_ckpt> --alpha 1.0 --output <out>`. The base is the pretrained Qwen3.5-9B both specialists were trained from, not the Shared SFT checkpoint |
| **Off-Policy Specialist SFT** | `baselines/mopd/offpolicy_specialist_sft/` | Three-stage specialist rollout, dataset build (`--filter-mode rft_success_only`), and FSDP2 SFT (see its [README](../baselines/mopd/offpolicy_specialist_sft/README.md)) |
| **Multi-Domain Online RL** | `experiments/mopd/mix_rl_plan.json` | Copy plan outside the git checkout, fill paths, then run `python -m agenticroborl.trainer.mopd.multi_round --plan /path/to/mix_rl_plan.json --deployment experiments/mopd/deployment.json --execute` |
| **Robo-MOPD (Ours)** | `experiments/mopd/robo_mopd_plan.json` | Copy plan outside the git checkout, fill paths, then run `python -m agenticroborl.trainer.mopd.multi_round --plan /path/to/robo_mopd_plan.json --deployment experiments/mopd/deployment.json --execute` |

## Repository Layout

| Path | Description |
| --- | --- |
| `agenticroborl/configs/mopd_config.example.json` | Student checkpoint path and one frozen specialist path per domain |
| `agenticroborl/trainer/mopd/sampling.py` | Grouped task-seed schedule (`random_task_groups`, disjoint across rounds) |
| `agenticroborl/trainer/mopd/robot_rollout.py` | Closed-loop student rollout runner across `libero_pro` and `robocasa` |
| `agenticroborl/trainer/mopd/pool.py` | Distributed worker pool with work-stealing across allocated GPU slots |
| `agenticroborl/trainer/mopd/data.py` | Per-round manifest builder (group filtering, post-completion trim, $L=16$ subsampling) |
| `agenticroborl/trainer/mopd/score.py` | Frozen specialist teacher log-probability scoring via multi-image vLLM |
| `agenticroborl/trainer/losses.py` | Token alignment, advantage clipping, and native `verl` distillation loss |
| `agenticroborl/trainer/loss_norm.py` | Episode-token and preset domain-balanced loss normalization |
| `agenticroborl/trainer/mopd/success_boundary.py` | Finds the turn that first solved an episode, for the post-completion trim |
| `agenticroborl/trainer/train_verl.py` | FSDP2 distributed training entrypoint supporting Robo-MOPD and Online RL |
| `agenticroborl/trainer/mopd/round.py` | Single-round orchestrator: manifest -> teacher scoring -> student update |
| `agenticroborl/trainer/mopd/first_round.py` | Checkpoint verification and persistence helpers (`verify_checkpoint` used by `multi_round.py`, `persist` by `robot_rollout.py`), plus a standalone four-GPU launcher for one short first round; `multi_round.py` does not need it |
| `agenticroborl/trainer/mopd/multi_round.py` | Multi-round continuation controller supporting Pure Robo-MOPD and Multi-Domain Online RL |
| `agenticroborl/data/chat_dataset.py` | Multimodal per-turn chat-template rendering aligned with vLLM inference |
| `agenticroborl/trainer/sft/mopd/build_mix_index.py` | Pools and deterministically shuffles per-domain SFT indices (LIBERO-PRO + RoboCasa) for $\pi_{\theta_0}$ |
| `agenticroborl/trainer/sft/mopd/train_fsdp.py` | FSDP2 SFT trainer for Stage-1 RoboCasa SFT and dual-domain Mixed SFT (chunked CE, CPU activation offload, `--init_dcp`) |
| `runner/cells.py` | Episode cell status classification and shared-storage tar mirroring |
| `experiments/mopd/robo_mopd_plan.json` | Main Robo-MOPD 8-round grouped-rollout plan (`schema: 2`, 48 + 30 active task pool) |
| `experiments/mopd/mix_rl_plan.json` | Multi-Domain Online RL baseline template (`distillation_coef: 0.0`) |
| `baselines/mopd/offpolicy_specialist_sft/` | Off-Policy Specialist SFT baseline (rollout collection, dataset builder, FSDP2 trainer) |
| `baselines/mopd/weight_averaging.py` | Weight Averaging (Model Soup) consolidation baseline for safetensors checkpoints |
| `tests/mopd/` | CPU unit test suite (111 tests covering grouped sampling, manifest filtering, loss normalization, continuation, the multi-node sampling pool, and weight averaging) |

## Requirements

Robo-MOPD calls `verl.trainer.distillation.losses.distillation_ppo_loss` directly from a
source checkout of [`verl`](https://github.com/volcengine/verl) at the commit pinned in
[`3rdparty/verl/UPSTREAM`](../3rdparty/verl/UPSTREAM) (`7e14b6be`, version `0.10.0.dev`), passed via `--verl-src`;
`bash scripts/install_verl.sh` makes that checkout in `3rdparty/verl/src`. Closed-loop rollouts use patched external RPent checkouts (`patches/rpent/rpent_rl_f70d720.patch` for `libero_pro` and `patches/rpent/rpent_v2_19d4079.patch` for `robocasa`; see [`patches/rpent/README.md`](../patches/rpent/README.md)), and specialist scoring uses vLLM
with multimodal multi-image support.

## Running One Round or Multi-Round Continuation

Copy `agenticroborl/configs/mopd_config.example.json` to `agenticroborl/configs/mopd_config.json` and set your local checkpoint paths:

```json
{
  "student_model": "/path/to/student/checkpoint",
  "teachers": {
    "libero_pro": "/path/to/teacher/libero_pro",
    "robocasa": "/path/to/teacher/robocasa"
  }
}
```

Single round:

```bash
python -m agenticroborl.trainer.mopd.round --config agenticroborl/configs/mopd_config.json \
  --libero-root /path/to/rollouts/libero_pro \
  --robocasa-root /path/to/rollouts/robocasa \
  --policy-version r1_student \
  --output /path/to/round_output \
  --verl-src /path/to/verl \
  --teacher-python /path/to/envs/planner-vllm/bin/python \
  --train-python /path/to/envs/train/bin/python \
  --gpus 0,1,2,3,4,5,6,7 --tensor-parallel 1 --max-model-len 262144 \
  --batch 128 --steps 8 --turns-per-episode 16 --drop-post-success --execute
```

Inspect the 8-round continuation schedule without launching GPU workers (dry-run `plan_only`), then add `--execute` to launch:

```bash
# 1. Copy experiments/mopd/robo_mopd_plan.json to a path OUTSIDE this git checkout
#    (multi_round.py --execute enforces a clean git working tree) and fill in your paths.
# 2. Copy experiments/mopd/deployment.example.json -> experiments/mopd/deployment.json (gitignored)
#    and set MOPD_NODE_ID=node-0 when executing.
# 3. Dry-run (prints plan_only without launching GPUs):
python -m agenticroborl.trainer.mopd.multi_round --plan /path/to/robo_mopd_plan.json \
  --deployment experiments/mopd/deployment.json
# 4. Launch all 8 rounds (add --execute):
python -m agenticroborl.trainer.mopd.multi_round --plan /path/to/robo_mopd_plan.json \
  --deployment experiments/mopd/deployment.json --execute
```

With `"sampling_pool": null`, as in the example deployment, everything runs on one machine: `gpus`
lists the sampling GPUs (the first half sample `libero_pro`, the second half `robocasa`, so at
least 2 are needed). Teacher
scoring and training do not read `gpus`; they use all GPUs of the node, `0` to
`gpus_per_node - 1` (default 8). To spread sampling over several machines, see
[Multi-Node Sampling](#multi-node-sampling).

## Resuming an Interrupted Run

`multi_round` writes `<output>/status.json` when it starts. If that file already exists, a plain
rerun stops with `FileExistsError: Use explicit recovery after checking the previous controller`,
so that two controllers never write into the same run. After checking that no controller of this
run is still alive, rerun the same command with `--resume-run`:

```bash
python -m agenticroborl.trainer.mopd.multi_round --plan /path/to/robo_mopd_plan.json \
  --deployment experiments/mopd/deployment.json --execute --resume-run
```

Finished episodes, teacher scores and checkpoints are reused, and the controller continues from
the first unfinished step. Do not delete `status.json` by hand to restart a run.

## Multi-Node Sampling

Sampling and teacher scoring can be spread over several machines that share one directory, with
`agenticroborl/trainer/mopd/pool.py`. The controller (`multi_round`) writes job files into a pool
directory; one worker per GPU picks up the jobs of its slot and runs them.

**Setup.** In `deployment.json` (the example file lists these keys; `"sampling_pool": null` keeps
everything on one machine), set:

```json
{
  "sampling_pool": "/shared/mopd/pool",
  "sampling_nodes": ["node-0", "node-1"],
  "gpus_per_node": 8,
  "sampling_scratch": "/tmp/mopd_episodes"
}
```

- `sampling_pool` must be on storage that every node and the controller can read and write.
  The plan's `"output"` can be anywhere on that shared storage.
- Set `gpus_per_node` explicitly; it must be even. Node `i` (the `i`-th entry of
  `sampling_nodes`) owns the worker slots `i * gpus_per_node` to `(i + 1) * gpus_per_node - 1`;
  slot `s` runs on GPU `s % gpus_per_node` of its node. On every node the first half of the GPUs
  sample `libero_pro` and the second half `robocasa`; a slot that finishes early helps the other
  domain.
- `sampling_scratch` (default `~/mopd_continue/episodes`) is where a worker writes the episodes in
  flight; each finished episode is then copied to the shared run directory. The controller writes
  this path into each job, so it must name a usable directory on every node: a node-local disk
  mounted at the same path everywhere (recommended), or a shared directory. Each job gets its own
  subdirectory.
- `deployment["environment"]` (for example `HARNESS_VLA_ROOT` and `ROBOCASA_WORK_ROOT`) is passed
  to every job, so all nodes need the same paths for the robot code, Python environments and
  checkpoints.
- Teacher scoring jobs run on all slots. Training runs on the controller's machine, or across
  nodes through the pool when there is more than one node and `batch` is divisible by the total
  number of GPUs used.

**Start the workers before the controller**, one per slot, on the node that owns the slot, from a
checkout of the commit that the controller runs. The controller stops if a slot it needs has no
recent heartbeat.

```bash
# on node-1 with gpus_per_node 8: slots 8..15
export MOPD_NODE_ID=node-1        # must equal sampling_nodes[slot // gpus_per_node]
for slot in $(seq 8 15); do
  python -m agenticroborl.trainer.mopd.pool --pool /shared/mopd/pool --slot $slot \
    --pod node-1 --commit $(git rev-parse HEAD) &
done
```

Then start `multi_round` on the first node with `MOPD_NODE_ID=node-0`. Worker logs and locks go to
`$MOPD_POOL_LOCAL_ROOT/slot_<slot>` (default `~/mopd_continue/pool_workers`). When the run
finishes, the controller writes `<sampling_pool>/run_complete.json` and the workers exit.
Stopping or killing the controller does not stop the workers, so a resumed controller can use
them again.
Workers read `run_complete.json` and `<sampling_pool>/../runs/status.json` all the time; do not
delete either file while workers are running.

Use a new, empty `sampling_pool` directory (and a new `<sampling_pool>/../runs`) for every new
run; only `--resume-run` of the same run reuses it. Job ids do not name the run, so a second run
in an old pool stops with `Existing plan changed`, and a finished `../runs/status.json` makes new
workers exit at once. Start the workers before the run finishes: a worker started after
`run_complete.json` was written waits idle until you stop it.

**Recovery.** There are no automatic retries. A worker whose heartbeat is older than 180 s, or a
failed job, stops the controller, and a failed job also stops its worker. To recover:

1. Bring the worker back on the node that owns the slot (a replacement node is started with the
   same `MOPD_NODE_ID`).
2. Delete the failed job's result file `<sampling_pool>/results/<job id>.json`. The job id is in
   the controller's error message.
3. Rerun the controller with `--resume-run`. Episodes that already finished are not sampled again.

A worker killed without a chance to clean up (`kill -9`, out-of-memory kill, lost node) leaves its
job result at `running`, and the controller keeps waiting for it until the job deadline. Stop the
controller, kill the leftover `robot_rollout.py` processes of that slot on its node, then follow
steps 1-3 for that job.

## Training Conventions

- **Three-level loss normalization (`loss_norm: "episode_token"`)**: each selected token
  in episode $e$ of domain $d$ carries weight $1 / (|\mathcal{D}| \cdot |\mathcal{E}_d| \cdot T_e)$,
  preventing long failed trajectories from dominating concise completions and preserving
  equal $0.5 / 0.5$ domain weight even when active episode counts $|\mathcal{E}_d|$ differ.
- **Group filtering**: each round executes 32 groups of $K=6$ rollouts per domain. Pure
  Robo-MOPD drops all-success groups ($6/6$) while keeping both mixed and $0/6$ groups;
  Multi-Domain Online RL (`distillation_coef: 0.0`, `success_reward: "1.0"`) retains
  mixed-outcome groups with nonzero leave-one-out variance.
- **Clipping & optimization**: token log-probability gap clipped to $[-3.0, 5.0]$,
  asymmetric PPO ratio clipping $(\epsilon_-, \epsilon_+) = (0.20, 0.28)$, dual-clip cap
  $c = 3.0$, global batch size $128$ turns, constant learning rate $10^{-6}$, and one
  pass per round.

## Running CPU Unit Tests

```bash
PYTHONPATH=.:/path/to/verl pytest tests/mopd -q
python baselines/mopd/offpolicy_specialist_sft/test_smoke_cpu.py
```

## Robot VLA & Perception Checkpoint Layout

`agenticroborl/trainer/mopd/robot_rollout.py` resolves robot-side model weights under `--harness-root` (`$HARNESS_VLA_ROOT`, default `~/.local/share/harness_vla`) and `--robocasa-root` (`$ROBOCASA_WORK_ROOT`, default `~/robocasa_work`):

- `<harness-root>/checkpoints/RLinf-Pi05-LIBERO-130-fullshot-SFT` ($\pi_{0.5}$ VLA policy for `libero_pro`)
- `<harness-root>/checkpoints/sam3/sam3.pt` (SAM 3 perception server for `libero_pro`)
- `<robocasa-root>/checkpoints/rldx-1-ft-rc365` (RLDX-1 mobile manipulation VLA policy for `robocasa`)
