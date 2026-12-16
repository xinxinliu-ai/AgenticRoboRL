"""Publish the final SFT checkpoint as ``<mirror_dir>/last`` without ever nesting or losing a copy.

``cp -r src last`` copies INTO ``last/`` when ``last/`` already exists (a rerun into the same mirror
directory left ``last/checkpoint-N`` next to the old files). Here the new copy is built next to
``last`` and only swapped in after it has been checked file by file:

1. Finish any earlier interrupted publish (see below); ``src`` must carry ``COMPLETE``.
2. Copy ``src`` to ``<mirror_dir>/.last.tmp-<id>``.
3. Check the copy: the same set of files as ``src``, each with the same size and (by default) the
   same SHA-256. Any difference removes the temporary copy and leaves ``last`` untouched.
4. Write ``COMPLETE`` ("last") into the copy, move the old ``last`` aside to
   ``.last.old-<id>``, move the copy to ``last``. If that move fails, the old ``last`` is moved back.
5. Rename the old copy to ``.last.trash-<id>`` and delete it.

``.last.old-*`` therefore only ever names a complete previous ``last`` (half-deleted directories
carry the ``.last.trash-`` prefix). A process killed between the two moves of step 4 leaves no
``last`` but a ``.last.old-<id>``; the next call moves it back before doing anything else.
Leftover ``.last.tmp-*`` copies are incomplete by construction and are deleted.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Callable

TMP_PREFIX = ".last.tmp-"
OLD_PREFIX = ".last.old-"
TRASH_PREFIX = ".last.trash-"
MARKER = "COMPLETE"


def _rename(a: Path, b: Path) -> None:
    os.rename(a, b)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _files(root: Path) -> dict[str, Path]:
    return {str(p.relative_to(root)): p for p in root.rglob("*") if p.is_file() and p.name != MARKER}


def verify_copy(src: Path, dst: Path, mode: str = "sha256") -> None:
    """Raise ValueError unless ``dst`` holds exactly the files of ``src`` (ignoring COMPLETE)."""
    if mode not in ("sha256", "size"):
        raise ValueError(f"unknown verify mode {mode!r}")
    a, b = _files(src), _files(dst)
    if a.keys() != b.keys():
        missing, extra = sorted(a.keys() - b.keys()), sorted(b.keys() - a.keys())
        raise ValueError(f"file set differs: missing {missing[:5]}, extra {extra[:5]}")
    for rel, p in a.items():
        q = b[rel]
        if p.stat().st_size != q.stat().st_size:
            raise ValueError(f"size differs: {rel}")
        if mode == "sha256" and _sha256(p) != _sha256(q):
            raise ValueError(f"SHA-256 differs: {rel}")


def _remove(p: Path) -> None:
    if p.is_symlink() or not p.is_dir():
        p.unlink(missing_ok=True)
    else:
        shutil.rmtree(p, ignore_errors=True)


def _discard(p: Path, mirror: Path) -> None:
    """Delete ``p``, first renaming it to ``.last.trash-*`` so a partial delete never looks like a backup."""
    trash = mirror / (TRASH_PREFIX + p.name.split("-", 1)[-1])
    _rename(p, trash)
    _remove(trash)


def _recover(mirror: Path) -> None:
    last = mirror / "last"
    olds = sorted(mirror.glob(OLD_PREFIX + "*"))  # names start with a time stamp: last one is newest
    if not os.path.lexists(last) and olds:
        _rename(olds[-1], last)  # killed between the two moves: put the previous last back
        olds = olds[:-1]
    for p in olds:
        _discard(p, mirror)
    for p in [*mirror.glob(TMP_PREFIX + "*"), *mirror.glob(TRASH_PREFIX + "*")]:
        _remove(p)


def publish_last(src: str | os.PathLike, mirror_dir: str | os.PathLike, verify: str | None = None,
                 copy_function: Callable = shutil.copy2) -> Path:
    """Replace ``<mirror_dir>/last`` with a verified copy of ``src``; return the path of ``last``.

    ``verify``: "sha256" (default, reads both copies once) or "size"; default from env SFT_LAST_VERIFY.
    Raises on any failure; ``last`` is then either the previous one or absent if there was none.
    """
    src, mirror = Path(src), Path(mirror_dir)
    verify = verify or os.environ.get("SFT_LAST_VERIFY", "sha256")
    if verify not in ("sha256", "size"):
        raise ValueError(f"unknown verify mode {verify!r} (SFT_LAST_VERIFY: sha256 or size)")
    _recover(mirror)
    if not (src / MARKER).is_file():
        raise FileNotFoundError(f"{src} has no {MARKER}; refusing to publish it as last")
    tag = f"{time.time_ns():020d}-{uuid.uuid4().hex[:8]}"
    tmp, last, old = mirror / (TMP_PREFIX + tag), mirror / "last", mirror / (OLD_PREFIX + tag)
    try:
        shutil.copytree(src, tmp, copy_function=copy_function)
        verify_copy(src, tmp, verify)
        (tmp / MARKER).write_text("last\n", encoding="utf-8")
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    moved_old = False
    try:
        if os.path.lexists(last):
            _rename(last, old)
            moved_old = True
        _rename(tmp, last)
    except BaseException:
        if moved_old and not os.path.lexists(last):
            _rename(old, last)
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    if moved_old:
        try:
            _discard(old, mirror)
        except OSError:  # last is already the new copy; the next call cleans this up
            pass
    return last
