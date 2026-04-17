from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import socket
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

LOGGER = logging.getLogger(__name__)


def setup_logging(level: str = "INFO") -> None:
    """Configure module-wide logging with a compact formatter."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def stable_hash_dict(payload: dict[str, Any]) -> str:
    """Return a deterministic short hash for nested JSON-serializable dicts."""
    serial = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(serial.encode("utf-8")).hexdigest()[:16]


def make_rng(seed: int | None) -> np.random.Generator:
    """Create a deterministic RNG. If seed is None, use entropy from OS."""
    return np.random.default_rng(seed)


def combined_seed(*parts: int) -> int:
    """Combine integer seed components deterministically into uint32 space."""
    h = hashlib.sha1(":".join(str(p) for p in parts).encode("utf-8")).hexdigest()
    return int(h[:8], 16)


def git_commit_or_unknown(cwd: str | Path | None = None) -> str:
    """Best-effort lookup of the current git commit hash."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd) if cwd else None,
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except Exception:
        return "unknown"


def runtime_metadata(extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Collect reproducibility metadata for archival with simulation data."""
    md = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python_version": sys.version,
        "pid": os.getpid(),
        "git_commit": git_commit_or_unknown(),
        "numpy_version": np.__version__,
    }
    if extra:
        md.update(extra)
    return md


@dataclass(frozen=True)
class SweepPoint:
    """Immutable representation of one parameter-set in a sweep."""

    values: dict[str, Any]

    @property
    def key(self) -> str:
        return stable_hash_dict(self.values)
