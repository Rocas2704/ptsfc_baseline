"""
Run bookkeeping: every pipeline run gets its own folder and a manifest.json, so any submission can
be traced back to the exact code, configuration and data it was made from.

    runs/<forecast date>/<UTC timestamp>_<user>/     every run (preview or final), never overwritten
    submissions/<forecast date>/                    the ONE file uploaded that week (+ its manifest)

The manifest records: forecast date, information cutoff (run time), latest observation used per
series, git commit / branch / uncommitted changes, the full configuration, SHA-256 of every cache
file in data/, and package versions.
"""
import datetime as dt
import getpass
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _git(*args):
    try:
        out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=30)
        return out.stdout.strip() if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def git_info():
    """Commit, branch and the tracked files with uncommitted changes (untracked files are ignored)."""
    dirty = _git("status", "--porcelain", "--untracked-files=no")
    return dict(commit=_git("rev-parse", "HEAD"), branch=_git("rev-parse", "--abbrev-ref", "HEAD"),
                dirty_files=[line[3:] for line in dirty.splitlines()] if dirty else [],
                user=_git("config", "user.name") or getpass.getuser())


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def data_hashes(dir_data):
    if not os.path.isdir(dir_data):
        return {}
    return {name: sha256(os.path.join(dir_data, name)) for name in sorted(os.listdir(dir_data))
            if os.path.isfile(os.path.join(dir_data, name))}


def versions():
    out = dict(python=sys.version.split()[0], platform=platform.platform())
    for mod in ("numpy", "pandas", "scipy", "matplotlib", "requests"):
        try:
            out[mod] = __import__(mod).__version__
        except ImportError:
            out[mod] = None
    return out


def _slug(text):
    return "".join(c if c.isalnum() else "-" for c in str(text)).strip("-").lower() or "user"


def new_run_dir(base, fd, user):
    """runs/<YYYY-MM-DD>/<YYYYMMDDTHHMMSSZ>_<user>/ (created; unique per run)."""
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = os.path.join(base, f"{fd:%Y-%m-%d}", f"{stamp}_{_slug(user)}")
    os.makedirs(path, exist_ok=False)
    return path


def _jsonable(x):
    if isinstance(x, (pd.Timestamp, dt.datetime, dt.date)):
        return x.isoformat()
    if isinstance(x, (set, tuple)):
        return list(x)
    if hasattr(x, "item"):                       # numpy scalars
        return x.item()
    return str(x)


def write_manifest(path, **fields):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(fields, f, indent=2, default=_jsonable, ensure_ascii=False)
    return path


def submission_dir(base, fd):
    return os.path.join(base, f"{fd:%Y-%m-%d}")


def guard_final(base, fd, filename, force=False):
    """
    Refuse to overwrite the week's final submission. With force=True the existing files are moved to
    submissions/<date>/superseded/<timestamp>/ (never deleted), so the history stays auditable.
    """
    target = submission_dir(base, fd)
    existing = os.path.join(target, filename)
    if not os.path.exists(existing):
        os.makedirs(target, exist_ok=True)
        return target
    if not force:
        raise SystemExit(f"A final submission for {fd:%Y-%m-%d} already exists: {existing}\n"
                         "Use --force to replace it (the old files are kept in superseded/).")
    keep = os.path.join(target, "superseded", dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    os.makedirs(keep)
    for name in os.listdir(target):
        if name != "superseded":
            shutil.move(os.path.join(target, name), os.path.join(keep, name))
    return target
