"""Локальная очередь заданий: train → eval → gate."""

from __future__ import annotations

from g1_jobs.spec import CampaignJobSpec

__all__ = ["CampaignJobSpec", "run_campaign_job"]


def __getattr__(name: str):
    if name == "run_campaign_job":
        from g1_jobs.runner import run_campaign_job

        return run_campaign_job
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")