# Known install issues

The three issues below hit every fresh install of the RPent environment
([Installation → RPent](getting_started/installation.md#rpent)); none is specific to a GPU vendor.
Items 1–2 were reported in
[#3](https://github.com/xinxinliu-ai/AgenticRoboRL/issues/3), and item 3 in
[#7](https://github.com/xinxinliu-ai/AgenticRoboRL/issues/7).

To apply all three fixes at once (and verify the resulting LIBERO-PRO assets),
run:

```bash
RPENT_ENV=/path/to/rpent_venv bash scripts/fix_rpent_install.sh
```

Or apply each fix individually below.

## 1. sam3 0.1.4 ships without its BPE vocabulary

**Symptom:** the sam3 server fails at startup with a `FileNotFoundError`
pointing at `assets/bpe_simple_vocab_16e6.txt.gz`.

**Cause:** the PyPI package loads this CLIP BPE vocabulary at startup but does
not include it in the wheel.

**Fix:** download the identical file from
[openai/CLIP](https://github.com/openai/CLIP) into the installed package:

```bash
BPE=$($RPENT_ENV/bin/python -c "import os, sam3; print(os.path.join(os.path.dirname(os.path.dirname(sam3.__file__)), 'assets', 'bpe_simple_vocab_16e6.txt.gz'))")
mkdir -p "$(dirname "$BPE")" && curl -fsSL -o "$BPE" https://github.com/openai/CLIP/raw/main/clip/bpe_simple_vocab_16e6.txt.gz
```

## 2. liberopro's floor-mounted robots crash robosuite 1.5.2

**Symptom:** environment creation fails for every `libero_object_*` cell, with
robosuite unable to look up `None` in its `BASE_MAPPING`.

**Cause:** the robots' `default_base` returns `None` — robosuite 1.4's way of
saying "no mount". robosuite 1.5.2 looks the value up in `BASE_MAPPING`, whose
name for "no mount" is `"NullMount"`.

**Fix:** patch the installed package:

```bash
$RPENT_ENV/bin/python - <<'EOF'
import glob, os, re
import liberopro.liberopro.envs.robots as pkg
for f in sorted(glob.glob(os.path.join(os.path.dirname(pkg.__file__), "*.py"))):
    src = open(f).read()
    new = re.sub(r"(def default_base\(self\):\s*\n\s*return )None\b", r'\1"NullMount"', src)
    if new != src:
        open(f, "w").write(new)
        print("patched:", os.path.basename(f))
EOF
```

> [!NOTE]
> Reinstalling the RPent extras restores liberopro's original files and
> silently undoes this edit — re-run the snippet above after any reinstall.

## 3. liberopro ships 0-state init files for three LIBERO-PRO tasks

**Symptom:** `libero_spatial_task` tasks 3 and 7 and `libero_10_task` task 2
have 0 initialization states (tracked upstream in
[RLinf/RPent#246](https://github.com/RLinf/RPent/issues/246)), so 30 of the
800 LIBERO-PRO evaluation episodes cannot run (and
`runner/check_libero_assets.py` aborts before evaluation).

**Cause:** the `rpent-liberopro` package bundles 0-state placeholder
`.pruned_init` archives for those three perturbation tasks.

**Fix:** sync the complete `bddl_files/` and `init_files/` from the official
Hugging Face dataset
[`zhouxueyang/LIBERO-Pro`](https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro)
(all 80 tasks × 50 init states) into the directories `liberopro` reads from:

```bash
HF_HUB_OFFLINE=0 $RPENT_ENV/bin/python - <<'EOF'
import os, shutil, tempfile
import liberopro.liberopro as lp
from huggingface_hub import snapshot_download

bddl_dst = os.path.abspath(lp.get_libero_path("bddl_files"))
init_dst = os.path.abspath(lp.get_libero_path("init_states"))
with tempfile.TemporaryDirectory() as tmp:
    snapshot_download(
        repo_id="zhouxueyang/LIBERO-Pro",
        repo_type="dataset",
        local_dir=tmp,
        allow_patterns=["bddl_files/**", "init_files/**"],
    )
    shutil.copytree(os.path.join(tmp, "bddl_files"), bddl_dst, dirs_exist_ok=True)
    shutil.copytree(os.path.join(tmp, "init_files"), init_dst, dirs_exist_ok=True)
print("Synced into:", bddl_dst, init_dst)
EOF
```

Verify from the repo root that all 8 suites × 10 tasks report 50 init states
each:

```bash
$RPENT_ENV/bin/python runner/check_libero_assets.py --libero-type pro \
  --suite libero_spatial_task --suite libero_spatial_swap \
  --suite libero_object_task --suite libero_object_swap \
  --suite libero_goal_task --suite libero_goal_swap \
  --suite libero_10_task --suite libero_10_swap \
  --tasks 0-9
```

> [!NOTE]
> Reinstalling the RPent extras overwrites `liberopro`'s bundled assets back
> to the placeholders — re-run the sync snippet above after any reinstall.
