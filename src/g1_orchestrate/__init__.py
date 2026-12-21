"""Локальная оркестрация симуляций (один ПК, несколько процессов)."""

from .local import JobResult, run_job
from .manifest import JobManifest, load_manifest, save_manifest

__all__ = [
    "JobManifest",
    "JobResult",
    "load_manifest",
    "run_job",
    "save_manifest",
]