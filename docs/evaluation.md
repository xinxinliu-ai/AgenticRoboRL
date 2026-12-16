# Evaluation

## Initial states

Every task in `tasks.jsonl` has three disjoint lists of initial states: `init_ids` for training rollouts,
`val_init_ids` for choosing checkpoints and the training pool, and `eval_init_ids` for the reported numbers. `eval`
has no default for `--init-key`: every evaluation names the inits it runs.

```bash
# evaluate the checkpoint chosen on the validation inits
python -m agenticroborl.trainer.rl.local eval --config harnesses/capx_libero/harness.yaml --run-dir runs/capx/g0 --weights <ckpt> --tag v015 \
       --init-key eval_init_ids --shard 0/8 --var gpu=0 --var model_port=18110 --var proxy_port=18210
```

On RPent, evaluation follows the protocol of Harness VLA: the planner talks to the model server directly with its own
sampling settings (`eval.direct`), 8 LIBERO-PRO suites x 10 tasks x initial states 1-10. Training rollouts use initial
states 11-44; checkpoints and the training pool are chosen on initial states 45-49.

## Three benchmarks

- **LIBERO-PRO**: 800 episodes via `harnesses/rpent_libero/harness.yaml` and `agenticroborl/trainer/rl/local.py eval`.
  The evaluation passes RPent's simplified wrap-up rule `--finish-rule direct` by default, as every Robo-MOPD
  evaluation on LIBERO-PRO did; it needs an RPent checkout with `rpent_rl_f70d720.patch`. The evaluations of the
  single-domain RL run (its task pools and the v006 checkpoint) and of the first paper ran without the rule: add
  `--var finish_rule_args=` to reproduce those.
- **LIBERO-Plus**: 10,030 perturbed episodes via `runner/node_launcher.sh` with `QB_SETTINGS=settings_libero_plus.env`
  and `runner/cells_libero_plus.py`.
- **RoboCasa** zero-shot:
  ```bash
  python -m agenticroborl.trainer.mopd.robot_rollout \
    --config /path/to/config.json --domain robocasa --gpu 0 --output /path/to/eval_out \
    --policy-version eval-v0 --planner-python /path/to/planner/bin/python \
    --robot-python /path/to/robocasa/bin/python --robot-code /path/to/RPent_v2_19d4079_patched \
    --task-name KettleBoiling --seed 1 --evaluation --execute
  ```
  (connects directly to vLLM with evaluation sampling `temp=1.0, top-p=0.95, top-k=20, presence-penalty=1.5` on held-out seeds `1..5`; pass `--cells /path/to/cells.json` instead of `--task-name`/`--seed` to evaluate a full task list), or `rpent.cli.main --robot robocasa`
  with `RPENT_ROBOCASA_ZERO_SHOT=1` via `patches/rpent/rpent_v2_19d4079.patch`.

  Image limits, as in the paper's exams: with `--evaluation`, vLLM accepts at most 128 images per request
  (`--limit-mm-per-prompt.image 128`, for RoboCasa and LIBERO-PRO alike; training rollouts use 512, as the paper's
  training runs did). For RoboCasa, `--evaluation` also sets `PLANNER_MAX_HISTORY_IMAGES=120`: the planner keeps
  only the 120 newest history images and replaces older ones with a text placeholder, so long kitchen episodes stay
  under the 128 limit. The patched RoboCasa env server also carries the paper's snow-frame fix (a stale robosuite
  render context is freed in its own GL context, so camera images do not turn into noise). When you run
  `rpent.cli.main --robot robocasa` yourself, serve vLLM with `--limit-mm-per-prompt.image 128` and set
  `PLANNER_MAX_HISTORY_IMAGES=120` and `QWEN_MAX_IMAGES=128` in the RPent environment.

Before running on GPUs slower than about 160 tokens/s, calibrate `--planner-timeout-s` as described below.

## Reproducing our numbers: hardware speed and the episode time limit

If your reproduced success rates come out several points **below** ours, read this page before
concluding anything about the model. In short:

1. Run `python scripts/speed_check.py --base-url http://127.0.0.1:18100/v1 --model <served-model-name>` — it measures your GPU's generation speed and prints the
   `--planner-timeout-s` value to set.
2. Run the evaluation with that value.
3. Report your timeout rate together with the success rate.

### Why slower GPUs produce lower scores

Each episode is force-stopped after `--planner-timeout-s` seconds of wall-clock time and counted as
a **failure**. The default (set in `runner/settings.env`) was calibrated on our reference hardware
(~160 tokens/s generation throughput under evaluation load), where no episode comes close to the
limit.

On a GPU that generates tokens 2–3× slower, every episode takes 2–3× longer, so the longest
episodes start hitting the limit. Each one is recorded as a failure — not because the model failed,
but because the clock ran out. In our measurements this deflated the headline success rate by 4–5
percentage points with identical weights.

### How to tell whether your scores were clipped

Two checks; either is sufficient:

1. **Timeout rate.** The run report counts the episodes that hit the limit. If it is not ≈0%, your
   numbers are not comparable to ours — raise the limit and rerun.
2. **Time distribution of failed episodes.** If many failed episodes cluster in a narrow band just
   above your `--planner-timeout-s` value, they were cut by the clock, not finished by the model. A
   healthy run has its longest episode well below the limit.

### Setting the limit

`scripts/speed_check.py` sends a fixed request matching the evaluation's load (a long-context
prompt, 4 concurrent requests by default matching `--max-num-seqs 4`, configurable via `--concurrency`) to your model server, measures your throughput, and prints
the `--planner-timeout-s` value to use: the default, scaled by (reference throughput ÷ yours).
When raising `--planner-timeout-s` above `7200`, also raise `episode.timeout_s` in `harnesses/rpent_libero/harness.yaml` (default `7500`) so the outer controller does not kill episodes early.

**A larger limit cannot inflate scores.** What limits the model is its hardware-independent budget —
at most 100 planner turns, up to 32,768 output tokens per turn, and a 262,144-token context window. Once no episode hits the time limit, raising
it further changes nothing: every episode already ends either in success or by exhausting that
budget. We verified this directly on ~2× slower hardware: raising the limit removed the timeouts
and left the score unchanged. The time limit exists only to kill stuck episodes.

### RoboCasa limits used in the paper

The paper's RoboCasa exams did not measure throughput at run time. They used one of two fixed
per-episode limits, chosen by the GPU type of the exam:

| GPU used for the exam | Planner limit | Whole-process kill |
|---|---|---|
| GB200, B200 (the reference speed, about 160 tokens/s) | 7200 s | 7800 s |
| H100 | 12200 s | 12800 s |

The H100 value is 7200 s × 1.69. On H100 the planner generated tokens 2.2× slower (72 vs 160
tokens/s for the same request) and the robot-arm tool calls took 1.1× longer. On the reference exams
the planner took 54% of an episode's time and the tools 46%, so the factor is 0.54 × 2.2 + 0.46 × 1.1
≈ 1.69. This factor is smaller than the plain throughput ratio that `scripts/speed_check.py` applies
(about 2.2 on H100), because the robot-arm calls do not slow down as much as token generation.

To use the paper's settings for RoboCasa:

- On GB200- or B200-class GPUs, keep the default `--episode-timeout 7200` of
  `agenticroborl.trainer.mopd.robot_rollout`.
- On H100, pass `--episode-timeout 12200` (for `rpent.cli.main`, `--planner-timeout-s 12200`).
- On other GPUs, apply the same formula: 7200 × (0.54 × planner slowdown + 0.46 × tool slowdown).
  Measure the planner slowdown with `speed_check.py`.

### What to report

Whenever you publish or compare numbers from this evaluation, report all of:

| Field | Example |
|---|---|
| success / total episodes | 103/250 (41.2%) |
| success / completed episodes (excluding timeouts) | 103/248 (41.5%) |
| timeout rate | 0.8% |
| `--planner-timeout-s` used | default / default × 2.2 |
| measured throughput (`speed_check.py`) | 160 tok/s |

The first two rows agreeing (timeout rate ≈0) is the evidence that the clock did not affect your
result.

## How the paper's scores were counted

### Fixed denominators

Every reported score has a fixed denominator: **800** for LIBERO-PRO (8 suites × 10 tasks × initial
states 1-10) and **250** for RoboCasa (50 tasks × seeds 1-5). No cell was ever dropped from the
denominator. A cell that never produced a valid result was counted as a failure. When such cells
existed, the score was reported as two bounds: those cells counted as all failed and as all solved.

### Each cell ran once; no rerun until success

Each cell ran once. A failed cell was not run again until it succeeded. The exam handled each kind of
ending as follows:

- **Finished cells.** A cell ended by success, failure, the turn limit or the time limit. Its outcome
  counted as it was.
- **Model-side errors.** The cell ended in an error caused by the model's own output. Examples: the
  conversation outgrew the 262,144-token context window, a request carried more than 128 images, or
  the model repeatedly gave invalid tool arguments. Exams counted these cells as failures and did not
  run them again.
- **Cells that never really started.** Setup failed, or the model server was not up, and the cell
  failed within about 60 s. These cells were dispatched again in the same exam. No outcome had been
  seen yet, so this choice could not favour any result.
- **Cells interrupted mid-run.** The machine was preempted, a node was lost, or an infrastructure
  error came after more than about 60 s. These cells were not dispatched again in the same exam.
  Each one was either resumed from its last snapshot or given one makeup run, as described below.

The earliest exams used an older controller. It treated model-side errors as infrastructure
failures and dispatched those cells, and interrupted cells, again in the same exam. The paper's
scores do not use those reruns. Every cell that had been dispatched more than once was treated as
interrupted and scored by the makeup rule below.

### Resume and makeup rules

- **Snapshot resume.** Later exams saved a snapshot of the simulator and the planner after every
  turn. An interrupted cell continued from its last snapshot, on a machine of the same GPU type and
  CPU architecture. Snapshots from a different machine type were refused.
- **Conditional makeup.** A cell without a usable snapshot was run again from the start, but only
  under a threshold. The makeup counted only if it ran at least as far as the original run had got
  before the interruption:
  - On RoboCasa, the makeup had to reach turn *k*, the turn at which the original run was
    interrupted. If *k* was already the 100-turn limit, the cell was recorded as a failure and no
    makeup was run.
  - On LIBERO-PRO, the makeup had to run for at least *T* × the machine factor. *T* is the time from
    the start of the original run to its interruption, capped at 7200 s. The machine factors were
    1 for GB200, 2.14 for H100, and 3.67 for A100 and B200. Where the original run had saved
    per-turn snapshots, the threshold was turn *k* instead, as on RoboCasa.
- **First valid attempt counts.** A makeup that ended before its threshold was void, even if it
  solved the task, and the cell was run again. The first makeup that passed its threshold
  decided the cell, and any later attempt was ignored. A cell with five void makeups counted as 0.

A reported score is always the repaired score: clean cells plus makeup results. The success rate
over clean cells alone runs high, because interrupted cells are mostly long, hard episodes. It was
never reported.

Example, one LIBERO-PRO exam from the paper: 429 cells finished in one clean run and 413 of them
were solved. The other 371 cells were interrupted. Their makeups solved 170. The score was
413 + 170 = **583/800**.

### Getting comparable numbers with this release

The release differs from the paper's exam controller in three ways:

- `agenticroborl/trainer/rl/local.py` renames an unfinished episode directory to `.stale_*` and
  runs the cell again from the start, with no threshold.
- `agenticroborl.trainer.mopd.robot_rollout --evaluation` reruns a cell that fails validation up to
  two more times, then stops with an error.
- The evaluation reports leave out cells without a valid result. The report of
  `agenticroborl/trainer/rl/local.py eval` divides by its `valid` count, and the summary from
  `agenticroborl/trainer/mopd/data.py` excludes cells that failed for infrastructure reasons. The
  denominator can therefore be smaller than 800 or 250.

Like the paper's exams, the release counts model-side errors as failures and does not run them
again. This includes context overflow and other agent errors.

To get numbers comparable to the paper:

1. Run on machines that are not preempted. Then every cell finishes in one run and the rules
   above never apply.
2. Check that the summary counts 800 (LIBERO-PRO) or 250 (RoboCasa) episodes. Each cell the summary
   leaves out still counts in the denominator. Score it as a failure, or report the two bounds.
3. If a cell was interrupted after it really started, keep the first rerun only if it passes the
   threshold above. Do not keep rerunning a cell until it succeeds.
4. Report the RoboCasa time limit you used, as described in
   [RoboCasa limits used in the paper](#robocasa-limits-used-in-the-paper).
