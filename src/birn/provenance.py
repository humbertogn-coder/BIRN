"""Run metadata for reproducible manifests (master spec §7.3)."""

from __future__ import annotations

import datetime as _dt
import json
import os
import platform
import subprocess
from importlib import metadata
from pathlib import Path
from typing import Any

__all__ = ["git_revision", "run_metadata", "write_manifest"]

_PACKAGES = ("birn", "jax", "jaxlib", "diffrax", "equinox", "optax", "numpy", "scipy")


def git_revision(path: str | os.PathLike | None = None) -> dict[str, Any]:
    """Current Git SHA and whether the working tree has uncommitted changes."""
    cwd = Path(path) if path is not None else Path.cwd()
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=cwd,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        return {"sha": "unknown", "dirty": None}
    return {"sha": sha, "dirty": dirty}


def run_metadata(repo_path: str | os.PathLike | None = None) -> dict[str, Any]:
    """Collect environment, hardware, precision and version information."""
    import jax  # local import keeps this module importable without initializing JAX

    versions = {}
    for package in _PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "timestamp_utc": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
        "git": git_revision(repo_path),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "jax_devices": [str(d) for d in jax.devices()],
        "jax_enable_x64": bool(jax.config.read("jax_enable_x64")),
        "versions": versions,
    }


def write_manifest(path: str | os.PathLike, **sections: Any) -> Path:
    """Write a JSON manifest; ``sections`` typically include metadata, config and metrics."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(sections, indent=2, sort_keys=True, default=str) + "\n")
    return target
