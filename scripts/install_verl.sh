#!/usr/bin/env bash
# Put verl, at the commit pinned in 3rdparty/verl/UPSTREAM, into the training environment.
#
#   bash scripts/install_verl.sh            # checkout in 3rdparty/verl/src, editable install into $TRAIN_ENV
#   bash scripts/install_verl.sh --check    # only verify the checkout (pinned commit, no local edits)
#
# TRAIN_ENV is the Python environment that runs agenticroborl/trainer/train_verl.py (docs/getting_started/installation.md). The install uses
# --no-deps so that it never changes torch or transformers; verl's own requirements that TRAIN_ENV lacks are
# listed at the end (pip check). VERL_SRC overrides where the checkout lives.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
URL="$(sed -n 's/^url=//p' "$ROOT/3rdparty/verl/UPSTREAM")"
COMMIT="$(sed -n 's/^commit=//p' "$ROOT/3rdparty/verl/UPSTREAM")"
SRC="${VERL_SRC:-$ROOT/3rdparty/verl/src}"

check() {
  [ -d "$SRC/.git" ] || { echo "no verl checkout at $SRC (run: bash scripts/install_verl.sh)" >&2; return 1; }
  local head; head="$(git -C "$SRC" rev-parse HEAD)"
  [ "$head" = "$COMMIT" ] || { echo "verl at $SRC is $head, expected $COMMIT" >&2; return 1; }
  [ -z "$(git -C "$SRC" status --porcelain --untracked-files=no)" ] || { echo "verl at $SRC has local edits" >&2; return 1; }
  echo "verl OK: $SRC @ $COMMIT"
}

if [ "${1:-}" = "--check" ]; then check; exit; fi

if [ ! -d "$SRC/.git" ]; then
  tmp="$SRC.tmp.$$"
  rm -rf "$tmp"; mkdir -p "$tmp"
  git -C "$tmp" init -q
  git -C "$tmp" fetch -q --depth 1 "$URL" "$COMMIT"
  git -C "$tmp" checkout -q --detach FETCH_HEAD
  mv "$tmp" "$SRC"
fi
check

: "${TRAIN_ENV:?set TRAIN_ENV to the training environment (docs/getting_started/installation.md)}"
"$TRAIN_ENV/bin/python" -m pip install -q --disable-pip-version-check --no-deps -e "$SRC"
missing="$("$TRAIN_ENV/bin/python" -m pip check --disable-pip-version-check 2>/dev/null | grep -i '^verl ' || true)"
if [ -n "$missing" ]; then
  echo "verl's requirements that $TRAIN_ENV does not satisfy (install them without changing torch / transformers):"
  echo "$missing"
fi
if ! "$TRAIN_ENV/bin/python" -c "import verl; print('import verl ->', verl.__file__)"; then
  echo "import verl failed in $TRAIN_ENV: install the packages listed above, then run this script again" >&2
  exit 1
fi
