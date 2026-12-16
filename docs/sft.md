# Supervised Fine-Tuning

The teacher trajectories used for SFT are not released. RL on RPent can start from the released SFT checkpoint
(see [Checkpoints](../README.md#-checkpoints)).

## RPent

Teacher: Qwen3.8-27B with Harness VLA's memory. Student: Qwen3.5-9B without it.

```
teacher transcripts (successful episodes on initial states 11-44)
  -> agenticroborl/trainer/sft/rpent/replay_build.py     each teacher turn replayed through the student's harness configuration: the exact
                                   request the student would receive, with tool calls the student may not make removed
  -> teacher_rewrite/              references to memory content removed from the teacher's reasoning (27B rewriter + judge)
  -> agenticroborl/trainer/sft/rpent/build_index.py      fixed training order
  -> agenticroborl/trainer/sft/rpent/train_fsdp.py       lr 1e-5, 10 warm-up steps, cosine to 10%, global batch 64
```

## RoboCasa & Dual-Domain Mixed SFT ($\pi_{\theta_0}$)

For Stage-1 single-domain RoboCasa SFT and dual-domain Mixed SFT (pooling LIBERO-PRO and RoboCasa adapted turns to form the shared Robo-MOPD initialization $\pi_{\theta_0}$):

```
per-domain frozen turn indices (e.g., LIBERO-PRO 40,047 + RoboCasa 15,734 = 55,781 turns)
  -> agenticroborl/trainer/sft/mopd/build_mix_index.py   pools sources, checks uniqueness/SHA-256, shuffles (seed 3407 ep1 / 3408 ep2)
  -> agenticroborl/trainer/sft/mopd/train_fsdp.py        FSDP2 hybrid-sharded SFT (lr 1e-5, warmup 10, cosine to 10%, global batch 64,
                                                          chunked CE, optional pinned-CPU activation offload, --init_dcp for ep2)
```

Passing a single-domain RoboCasa index directly to `agenticroborl/trainer/sft/mopd/train_fsdp.py` trains the Stage-1 RoboCasa specialist; passing the pooled `mix_index.jsonl` trains the dual-domain shared initialization $\pi_{\theta_0}$.
The trainer takes one `--replay_dir`, so for Mixed SFT first put the replay files of both domains (the episode JSON files and their `images/` subdirectory; images are named by content hash, so the two sets merge without collisions) into a single directory and pass that directory (the paper run unpacked 2,450 LIBERO-PRO and 1,350 RoboCasa episodes into one `replay/` directory, 3,800 episode JSON files).

With `--mirror_dir`, all three SFT trainers finish by copying the final checkpoint to `<mirror_dir>/last`: the copy is built next to the old `last/`, checked file by file (SHA-256 by default; `SFT_LAST_VERIFY=size` checks sizes only), and only then swapped in. Rank 0 does this after the other ranks have finished. If anything fails the trainer exits with status 1 and the previous `last/` is kept (if the job was killed between the two renames of the swap, it sits in `<mirror_dir>/.last.old-*` and the next publish moves it back).

## CaP-X

`agenticroborl/trainer/sft/capx/build.py` turns the teacher's recorded model calls (through the proxy) into samples rendered with the
student's chat template, then `agenticroborl/trainer/sft/capx/train_fsdp.py`.

## Next steps

- [Reinforcement Learning](rl.md) from the SFT checkpoint
