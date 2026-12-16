# Changes to RPent

Pick the RPent base commit and patch set for your task:

| Use case | RPent commit | Patches to apply (v0.2 default) |
|---|---|---|
| **LIBERO evaluation without `--finish-rule direct`** (first paper, v006) | `f70d720` | `rpent_f70d720.patch` + `rpent_f70d720_concurrency_fix.patch` |
| **LIBERO RL / `verl` / Robo-MOPD (`libero_pro`), and Robo-MOPD's LIBERO-PRO evaluation** | `f70d720` | `rpent_rl_f70d720.patch` (superset of eval patch) + `rpent_f70d720_concurrency_fix.patch` |
| **RoboCasa evaluation / Robo-MOPD (`robocasa`)** | `19d4079` | `rpent_v2_19d4079.patch` (upstream PR #150 concurrency fix is already built into `19d4079`) |

> **Reproducing the original LIBERO paper numbers:** Both papers' LIBERO experiments were run on `f70d720` **without** `rpent_f70d720_concurrency_fix.patch` (while RoboCasa at `19d4079` includes the fix natively). In v0.2, the default commands below include `rpent_f70d720_concurrency_fix.patch` for cleaner runs; to reproduce the exact original LIBERO environment, simply skip that second `git apply` line.

`rpent_f70d720.patch` applies to RPent at commit `f70d720` and gives the RPent code of the first paper's evaluations
and of the single-domain RL run's evaluations (its task pools and its v006 checkpoint) (8 files, +303 / -9 lines). This
patch does not change the planner's tools or RPent's control loop. It does not have `--finish-rule direct`: every
Robo-MOPD evaluation on LIBERO-PRO ran with that rule, so evaluate Robo-MOPD checkpoints on a `rpent_rl_f70d720.patch`
checkout (below).

```bash
git clone https://github.com/RLinf/RPent.git && cd RPent
git checkout f70d720
git apply --check /path/to/AgenticRoboRL/patches/rpent/rpent_f70d720.patch
git apply /path/to/AgenticRoboRL/patches/rpent/rpent_f70d720.patch
# Default in v0.2 (skip this line to match the paper's original LIBERO setup without the concurrency fix):
git apply /path/to/AgenticRoboRL/patches/rpent/rpent_f70d720_concurrency_fix.patch
git add -A && git write-tree        # with concurrency fix: c2cc16ec990cbacc506220b58ef5c7212d70e787
                                    # without concurrency fix: 11c44fcdedab126962be13ed3f477e0212932323
git commit -m "Apply AgenticRoboRL evaluation patches"
```

| Change | Files |
|---|---|
| `--knowledge-profile proven`: the zero-shot setting of Harness VLA. The planner gets the cross-task "proven levers" text whole and the guides, but no task memory and no global memory; its file tools can read only the guides and the episode's own output directory | `robots/libero/prompts/knowledge_eval.py` (new), `robots/libero/prompt_bundle.py`, `robots/libero/robot_spec.py`, `robots/libero/toolkit.py`, `rpent/cli/main.py`, `rpent/cli/dashboard.py` |
| `--no-send-back-thinking`: the planner's earlier reasoning is not sent back to the model in later turns; `--temperature`, `--top-p`, `--top-k`, `--presence-penalty`, `--generation-seed` passed to the model server | `rpent/planner/api_loop.py`, `rpent/planner/base.py`, `rpent/cli/main.py`, `rpent/cli/dashboard.py` |
| The transcript records `solved` (the simulator's success flag) and `agent_error`; `agenticroborl/data/adapters/rpent_libero.py` reads the reward from them | `rpent/cli/main.py` |

The RL rollouts of the paper ran on a later version of these files that additionally recorded simulator state for
an experiment not reported in the paper (off unless an environment variable is set; nothing of it reaches the planner).
That recording is not part of this patch; see `rpent_rl_f70d720.patch` below.

sha256 of `rpent_f70d720.patch`: `74380a09251aa42f516457b1f410415d7d7cd1aee84d661886c164e18b0860b7`

## Recommended for new experiments: concurrency fix (upstream PR #150 backport)

RPent at `f70d720` rejects overlapping tool calls: when the planner issues several tool calls in one
turn, the toolkit's single-operation lock fails all but one of them with `another tool operation is
still active`, and the planner spends extra turns recovering. Upstream fixed this in
[RLinf/RPent#150](https://github.com/RLinf/RPent/pull/150) (merged) by serializing a turn's tool
calls at the caller side. `rpent_f70d720_concurrency_fix.patch` backports that fix to `f70d720`
(2 files, +9 / -4 lines; the source changes are line-identical to the upstream fix, only the
insertion point of one keyword argument differs so the patch applies cleanly here).

It applies on bare `f70d720` as well as on top of `rpent_f70d720.patch` or `rpent_rl_f70d720.patch`, in either order.
Both evaluation patches together — the setup recommended for new evaluation experiments:

```bash
git clone https://github.com/RLinf/RPent.git && cd RPent
git checkout f70d720
git apply /path/to/AgenticRoboRL/patches/rpent/rpent_f70d720.patch
git apply /path/to/AgenticRoboRL/patches/rpent/rpent_f70d720_concurrency_fix.patch
git add -A && git write-tree        # c2cc16ec990cbacc506220b58ef5c7212d70e787
git commit -m "Apply AgenticRoboRL evaluation and concurrency patches"
```

**Note on reproducibility:** Both papers' LIBERO numbers (evaluations, RL training, and Robo-MOPD on `libero_pro`) were produced
on `f70d720` WITHOUT this fix, i.e. with the concurrency bug present — the planner's recovery turns after a
rejected call are part of the recorded trajectories. RoboCasa365 (`19d4079`) already includes upstream PR #150 natively.
In v0.2, default installation commands apply `rpent_f70d720_concurrency_fix.patch`; to match the original LIBERO paper environment, simply skip that second `git apply` line.

sha256 of `rpent_f70d720_concurrency_fix.patch`: `5b81f9e8acb5ce18ec76513eb97dbb35269499be1cba70aa1c909cd8b614a97e`

## RPent for RL rollouts, `verl` trainer, and Robo-MOPD (`libero_pro`)

`rpent_rl_f70d720.patch` applies to RPent at commit `f70d720` and provides everything used by online RL rollouts,
`runner/`, and Robo-MOPD on `libero_pro` (21 files). It is a superset of `rpent_f70d720.patch`: the evaluation changes
above, plus the reward module `rpent/reward/` (per-turn facts, rules, turn advantage, round consumption), the simulator
goal probe (`robots/libero/goal_probe.py`), the per-tool call context (`rpent/tools/call_context.py`), and the
simplified wrap-up rule `--finish-rule direct` with its guides (`robots/libero/guides/finish_direct/`). Apply ONE of
`rpent_f70d720.patch` or `rpent_rl_f70d720.patch`, not both.

`--finish-rule direct` changes only what the planner reads: after a solved task it is told to call `finish` next
instead of writing an audit. It does not end an episode by itself. Where the original runs used it:

| Run | `--finish-rule direct` |
|---|---|
| Robo-MOPD: every LIBERO-PRO rollout and evaluation | yes (`agenticroborl/trainer/mopd/robot_rollout.py`; the `eval.cmd` of `harnesses/rpent_libero/harness.yaml` by default) |
| RL rollouts of the `verl` line (`runner/settings.env`) | yes |
| single-domain RL run that produced v006: its rollouts, its task-pool evaluations and the v006 evaluation | no (pass `--var finish_rule_args=` to the harness evaluation) |
| first paper's evaluations | no |

```bash
git clone https://github.com/RLinf/RPent.git && cd RPent
git checkout f70d720
git apply --index /path/to/AgenticRoboRL/patches/rpent/rpent_rl_f70d720.patch
# Default in v0.2 (skip this line to match the paper's original LIBERO setup without the concurrency fix):
git apply --index /path/to/AgenticRoboRL/patches/rpent/rpent_f70d720_concurrency_fix.patch
git write-tree    # prints <tree>; then check the two subtrees:
                  # git rev-parse <tree>:rpent   with fix b677dfad68585d9817c17e7b1d1c3cd855e0e6ed, without fix 36f8429abbf17695eedfc328f4de898a77b8f87a
                  # git rev-parse <tree>:robots  5062b989dee8af40daefbe62204cbfa6bc0c2498 (both)
git commit -m "Apply AgenticRoboRL RL patches"
```

Point `RPENT_DIR` (or `"libero_code"` in `experiments/mopd/deployment.json`) at this committed checkout to run
`runner/` and `python -m agenticroborl.trainer.mopd.robot_rollout --domain libero_pro`.
(`runner/settings.env` automatically records the committed short SHA when `CODE_SHA` is left at `0000000`, or verifies
it if you pin `CODE_SHA` explicitly.)

sha256 of `rpent_rl_f70d720.patch`: `70808336a16c049a9eb06920cf5978af7582433672c3568cc4196b881f9de746`

## RPent v2 for RoboCasa evaluation and Robo-MOPD (`robocasa`)

`rpent_v2_19d4079.patch` applies to RPent v2 at commit `19d4079` and provides the zero-shot RoboCasa evaluation and
rollout setting (6 files, +218 / -8 lines):

```bash
git clone https://github.com/RLinf/RPent.git && cd RPent
git checkout 19d4079
git apply --index /path/to/AgenticRoboRL/patches/rpent/rpent_v2_19d4079.patch
git write-tree    # git rev-parse <tree>:rpent  = b692b27c472f11599fe63a6568248d4805770b97
                  # git rev-parse <tree>:robots = bf2d855f18a850346fdb3d753d7ba2aa6a74756c
git commit -m "Apply AgenticRoboRL RoboCasa patch"
```

| Change | Files |
|---|---|
| `--no-send-back-thinking` and the sampling settings, as in the LIBERO patch | `rpent/planner/api_loop.py`, `rpent/planner/base.py`, `rpent/cli/main.py` |
| `RPENT_ROBOCASA_ZERO_SHOT=1`: no memory layer at all (the zero-shot evaluation setting) | `robots/robocasa/memory.py`, `robots/robocasa/prompts/evaluate.py` |
| `PLANNER_MAX_HISTORY_IMAGES=N`: the planner keeps at most the N newest history images (older ones become a text placeholder; the text is kept), capped at `QWEN_MAX_IMAGES` (default 128) - 8, so a long episode never exceeds vLLM's per-request image limit. Off when unset. The paper's RoboCasa exams used 120 with a 128-image vLLM limit; `robot_rollout.py --evaluation --domain robocasa` sets both | `rpent/planner/api_loop.py` |
| Snow-frame fix: the env server makes robosuite free a stale render context in that context's own GL context. Without it, garbage collection of the context left by a reset can delete the live context's GL objects, and every later camera image is noise. The paper's RoboCasa exams ran with this fix | `robots/robocasa/env_server.py` |

Set `"robocasa_code"` in `experiments/mopd/deployment.json` (or pass `--robot-code /path/to/RPent_v2`) to this
committed checkout.

sha256 of `rpent_v2_19d4079.patch`: `17a14d5f50cd16163eb70b01e0bfc4d534337d285e7bd0181050e0fc90acdc4d`
