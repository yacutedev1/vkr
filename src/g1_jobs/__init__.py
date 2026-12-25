"""Локальная очередь заданий: train → eval → gate."""

from g1_jobs.runner import run_campaign_job
from g1_jobs.spec import CampaignJobSpec

__all__ = ["CampaignJobSpec", "run_campaign_job"]