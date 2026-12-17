"""Runtime RAM safety guard for streaming dataset operations."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import psutil


class MemoryLimitExceededError(MemoryError):
    """Raised when dataset processing exceeds configured RSS or system RAM limits."""


@dataclass
class MemoryGuard:
    """Periodically monitors process RSS and system RAM to prevent memory exhaustion."""

    max_rss_mb: Optional[float] = 8192.0
    max_system_ram_percent: Optional[float] = 92.0
    check_every: int = 1000

    def __post_init__(self) -> None:
        self._proc = psutil.Process(os.getpid())
        self._counter = 0
        self.peak_rss_mb = round(self._proc.memory_info().rss / (1024**2), 2)

    def check(self, force: bool = False) -> float:
        self._counter += 1
        if not force and (self._counter % max(1, self.check_every) != 0):
            return self.peak_rss_mb

        rss_mb = round(self._proc.memory_info().rss / (1024**2), 2)
        if rss_mb > self.peak_rss_mb:
            self.peak_rss_mb = rss_mb

        if self.max_rss_mb is not None and rss_mb > self.max_rss_mb:
            raise MemoryLimitExceededError(
                f"Process RSS ({rss_mb:.2f} MB) exceeded safety limit ({self.max_rss_mb:.2f} MB)."
            )

        if self.max_system_ram_percent is not None:
            sys_pct = psutil.virtual_memory().percent
            if sys_pct > self.max_system_ram_percent:
                raise MemoryLimitExceededError(
                    f"System RAM utilization ({sys_pct:.1f}%) exceeded safety limit ({self.max_system_ram_percent:.1f}%)."
                )

        return rss_mb
