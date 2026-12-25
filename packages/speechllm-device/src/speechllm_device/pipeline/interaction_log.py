"""
Interaction Log

One JSON object per line, one line per utterance, for reviewing sessions later.
It holds transcripts of a small child and of whoever else was in the room, so the
file is readable by its owner only and its size is bounded. Audio is never
stored, and nothing here leaves the device.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class InteractionLog:
    """Appends records, keeping the current file and one older one."""

    def __init__(self, path: Path, *, max_bytes: int):
        self._path = path
        self._old = path.with_name(path.name + ".1")
        self._max_bytes = max_bytes

    def append(self, record: dict[str, Any]) -> None:
        line = (json.dumps(record, ensure_ascii=False) + "\n").encode()
        try:
            self._path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            if self._path.exists():
                # Files from before this was enforced are world-readable.
                self._path.chmod(0o600)
                if self._path.stat().st_size + len(line) > self._max_bytes:
                    self._path.replace(self._old)
            fd = os.open(self._path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            with open(fd, "ab") as fh:
                if self._ends_mid_line():
                    fh.write(b"\n")
                fh.write(line)
        except OSError as e:
            # A full or read-only filesystem must not end the session.
            logger.warning("Could not write interaction log: %s", e)

    def _ends_mid_line(self) -> bool:
        """True after a power cut during a write, which would spoil the next record too."""
        with self._path.open("rb") as fh:
            if fh.seek(0, os.SEEK_END) == 0:
                return False
            fh.seek(-1, os.SEEK_END)
            return fh.read(1) != b"\n"
