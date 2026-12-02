"""Disk admission hooks. The original run shared a machine with other workloads and paced large
writes against a disk budget; this release admits everything and relies on the free-disk floor
(ROBOTICS_DOWNLOAD_FLOOR_GIB) that the converters and run_job.py check themselves."""
from __future__ import annotations


def admit(gb: float, what: str = "", reserve_gb: float = 0.0) -> bool:
    return True


def invalidate() -> None:
    return None
