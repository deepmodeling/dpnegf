"""Publish a complete set of wavefunction files from a sibling directory."""

import ctypes
import errno
import os
import re
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path


def _check_output(path):
    """Avoid replacing unrelated files or following a redirected output path."""
    if path.is_symlink() or not path.is_dir():
        raise ValueError(f"Expected a wavefunction output directory at {path}.")
    files = {"atomic_weights.csv", "eigenstates.npz", "atomic.png", "axial.png"}
    for item in path.iterdir():
        if item.name == "manifest.json" and item.is_file():
            continue
        if (re.fullmatch(r"k[0-9]{3,}", item.name) and not item.is_symlink()
                and item.is_dir() and all(f.name in files and f.is_file() for f in item.iterdir())):
            continue
        raise ValueError(f"Cannot replace wavefunction output containing unrelated files at {item}.")


def _exchange(left, right):
    """Atomically exchange two nonempty directories where supported."""
    libc = ctypes.CDLL(None, use_errno=True)
    a, b = os.fsencode(left), os.fsencode(right)
    if sys.platform == "darwin" and hasattr(libc, "renamex_np"):
        status = libc.renamex_np(a, b, 2)  # RENAME_SWAP
    elif sys.platform == "linux" and hasattr(libc, "renameat2"):
        status = libc.renameat2(-100, a, -100, b, 2)  # AT_FDCWD, RENAME_EXCHANGE
    else:
        return False
    if status == 0:
        return True
    error = ctypes.get_errno()
    if error in (errno.ENOSYS, errno.EINVAL, errno.ENOTSUP):
        return False
    raise OSError(error, os.strerror(error), str(right))


@contextmanager
def staged_wavefunctions(path):
    """Keep the previous manifest and all its files together until publication."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(dir=path.parent, prefix=".wavefunctions-"))
    try:
        yield stage
        if path.exists() or path.is_symlink():
            _check_output(path)
            if _exchange(stage, path):
                return
            # Filesystems without directory exchange need a rollback on rename failure.
            backup = stage.with_name(stage.name + ".previous")
            path.rename(backup)
            try:
                stage.rename(path)
            except BaseException:
                backup.rename(path)
                raise
            shutil.rmtree(backup, ignore_errors=True)
        else:
            stage.rename(path)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
