from __future__ import annotations

import argparse
import json

from g1_jobs.runner import run_campaign_job
from g1_jobs.spec import CampaignJobSpec


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="g1-jobs", description="Локальный прогон цепочки train-seeds → gate")
    parser.add_argument("spec", type=str, help="JSON-файл задания или inline '-' не поддерживается")
    args = parser.parse_args(argv)
    from pathlib import Path

    spec = CampaignJobSpec.from_json(Path(args.spec))
    result = run_campaign_job(spec)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())