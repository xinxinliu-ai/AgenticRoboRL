#!/usr/bin/env bash
# Apply the three post-install fixes required for a fresh RPent / LIBERO-PRO
# environment (see docs/install_known_issues.md):
#   1. Download sam3's missing CLIP BPE vocabulary.
#   2. Patch liberopro floor-mounted robots' default_base() for robosuite 1.5.2.
#   3. Sync the official zhouxueyang/LIBERO-Pro bddl_files and init_files.
#   4. Verify all 8 LIBERO-PRO suites x 10 tasks have non-empty init states.
#
# Usage:
#   RPENT_ENV=/path/to/rpent_venv bash scripts/fix_rpent_install.sh
#   # or:
#   bash scripts/fix_rpent_install.sh /path/to/rpent_venv

set -euo pipefail

if [[ $# -ge 1 ]]; then
    RPENT_ENV="$1"
fi

if [[ -z "${RPENT_ENV:-}" ]]; then
    echo "Usage: RPENT_ENV=/path/to/rpent_venv bash $0" >&2
    exit 1
fi

PY="$RPENT_ENV/bin/python"
if [[ ! -x "$PY" ]]; then
    echo "ERROR: Python interpreter not found or not executable: $PY" >&2
    exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "[1/4] Checking sam3 BPE vocabulary..."
BPE="$("$PY" -c "import os, sam3; print(os.path.join(os.path.dirname(os.path.dirname(sam3.__file__)), 'assets', 'bpe_simple_vocab_16e6.txt.gz'))")"
if [[ -s "$BPE" ]]; then
    echo "  already present: $BPE"
else
    mkdir -p "$(dirname "$BPE")"
    TMP_BPE="${BPE}.tmp.$$"
    trap 'rm -f "$TMP_BPE"' EXIT
    curl -fsSL -o "$TMP_BPE" \
        https://github.com/openai/CLIP/raw/main/clip/bpe_simple_vocab_16e6.txt.gz
    mv "$TMP_BPE" "$BPE"
    trap - EXIT
    echo "  downloaded: $BPE"
fi

echo "[2/4] Patching liberopro floor-mounted robots (None -> \"NullMount\")..."
"$PY" - <<'EOF'
import glob, os, re
import liberopro.liberopro.envs.robots as pkg

patched = []
for f in sorted(glob.glob(os.path.join(os.path.dirname(pkg.__file__), "*.py"))):
    with open(f, "r", encoding="utf-8") as fh:
        src = fh.read()
    new = re.sub(
        r"(def default_base\(self\):\s*\n\s*return )None\b",
        r'\1"NullMount"',
        src,
    )
    if new != src:
        with open(f, "w", encoding="utf-8") as fh:
            fh.write(new)
        patched.append(os.path.basename(f))

if patched:
    for name in patched:
        print("  patched:", name)
else:
    print("  already patched (no changes needed)")
EOF

echo "[3/4] Syncing official zhouxueyang/LIBERO-Pro bddl_files and init_files..."
HF_HUB_OFFLINE=0 "$PY" - <<'EOF'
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
print("  synced bddl_files ->", bddl_dst)
print("  synced init_files ->", init_dst)
EOF

echo "[4/4] Verifying LIBERO-PRO assets (8 suites x 10 tasks)..."
"$PY" "$REPO_ROOT/runner/check_libero_assets.py" --libero-type pro \
    --suite libero_spatial_task --suite libero_spatial_swap \
    --suite libero_object_task --suite libero_object_swap \
    --suite libero_goal_task --suite libero_goal_swap \
    --suite libero_10_task --suite libero_10_swap \
    --tasks 0-9

echo "All RPent post-install fixes applied and verified."
