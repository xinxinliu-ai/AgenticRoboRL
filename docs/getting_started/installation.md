# Installation

What to install for each part of the pipeline, and the environment variables the harness configs read.

## Software versions

| Component | Version |
|---|---|
| Python | 3.11 |
| Training (`TRAIN_ENV`) | torch 2.13.0, transformers 5.16 (verl at the pinned commit requires < 5.17), tensordict 0.10.0, flash-linear-attention 0.5.2; verl at the commit in [`3rdparty/verl/UPSTREAM`](../../3rdparty/verl/UPSTREAM) |
| Model server (`PLANNER_ENV`) | vLLM 0.28.0 |
| RPent (`RPENT_ENV`) | transformers 4.57.6, pydantic-ai-slim 2.49.0 |

## Training environment and verl

`agenticroborl/trainer/train_verl.py` runs on [verl](https://github.com/volcengine/verl)'s FSDP2 training engine. The commit is pinned in
`3rdparty/verl/UPSTREAM`; `scripts/install_verl.sh` checks it out into `3rdparty/verl/src` and installs it, editable
and without dependencies, into `TRAIN_ENV`:

```bash
export TRAIN_ENV=/path/to/train_env        # torch, transformers, tensordict as in the table above
bash scripts/install_verl.sh               # clone the pinned commit, pip install -e into $TRAIN_ENV
bash scripts/install_verl.sh --check       # later: the checkout is still the pinned commit, without local edits
```

The script installs with `--no-deps`, so it never changes torch or transformers, and then lists any of verl's own
requirements that `TRAIN_ENV` does not satisfy. Set `VERL_SRC` to keep the checkout elsewhere.

## Environment variables

| Variable | Harness | Meaning |
|---|---|---|
| `RPENT_DIR` | RPent | an RPent checkout at `f70d720` with the patches in `patches/rpent/` applied (see below) |
| `RPENT_ENV` | RPent | RPent's Python environment (with LIBERO-PRO) |
| `PI05_CHECKPOINT` | RPent | the frozen VLA (RLinf-Pi05-LIBERO-130-fullshot-SFT) |
| `SAM3_CHECKPOINT` | RPent | `sam3.pt` |
| `CAPX_DIR` | CaP-X | a CaP-X checkout with its LIBERO environment installed |
| `CAPX_PYTHON` | CaP-X | the Python of that environment (`.venv-libero/bin/python`) |
| `PLANNER_ENV` | both | an environment with vLLM 0.28 |
| `TRAIN_ENV` | both | the environment of `agenticroborl/trainer/train_verl.py`, with verl installed by `scripts/install_verl.sh` |

## RPent

1. Clone RPent and apply the patch set matching your task (see
   [`patches/rpent/README.md`](../../patches/rpent/README.md) for full commands and checksums):

   | Use case | RPent commit | Patches to apply (v0.2 default) |
   |---|---|---|
   | **LIBERO evaluation without `--finish-rule direct`** (first paper, v006) | `f70d720` | `rpent_f70d720.patch` + `rpent_f70d720_concurrency_fix.patch` |
   | **LIBERO RL / Robo-MOPD (`libero_pro`), and Robo-MOPD's LIBERO-PRO evaluation** | `f70d720` | `rpent_rl_f70d720.patch` (superset of eval patch) + `rpent_f70d720_concurrency_fix.patch` |
   | **RoboCasa eval / Robo-MOPD (`robocasa`)** | `19d4079` | `rpent_v2_19d4079.patch` (already includes upstream PR #150 concurrency fix) |

   `rpent_f70d720_concurrency_fix.patch` backports [RLinf/RPent#150](https://github.com/RLinf/RPent/pull/150)
   to serialize tool calls within a turn (preventing `another tool operation is still active` errors).
   Both papers' LIBERO numbers were originally produced on `f70d720` without this fix; to reproduce
   that exact LIBERO environment, simply skip the `rpent_f70d720_concurrency_fix.patch` line.
2. Set `RPENT_DIR`, `RPENT_ENV`, `PLANNER_ENV`, `TRAIN_ENV`, `PI05_CHECKPOINT` and `SAM3_CHECKPOINT` as described at the
   top of `harnesses/rpent_libero/harness.yaml`.

> [!NOTE]
> A fresh install needs three post-install fixes before everything will run:
> `sam3` 0.1.4 ships without a vocabulary file it loads at startup,
> liberopro's floor-mounted robots crash robosuite 1.5.2 during environment
> creation, and liberopro ships 0-state init files for three LIBERO-PRO tasks.
> Run `RPENT_ENV=/path/to/rpent_venv bash scripts/fix_rpent_install.sh` (or
> see [install_known_issues.md](../install_known_issues.md) for the
> individual fixes).

## CaP-X

Install CaP-X with its LIBERO environment (its `docs/libero-tasks.md`) and set `CAPX_DIR` and `CAPX_PYTHON`.
`harnesses/capx_libero/run_episode.py` runs one CaP-X trial for a given task and trial number with a given model URL,
without changing the CaP-X checkout: retries off, and CaP-X's per-request and per-trial time limits raised at run time.

## Next steps

- Run the whole loop: [Quick Start](quickstart.md)
