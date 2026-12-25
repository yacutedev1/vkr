from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CampaignJobSpec:
    kind: str = "ppo_train_seeds_gate"
    checkpoint: str | None = None
    seeds: tuple[int, ...] = (0, 1, 2)
    total_env_steps: int = 50_000
    nworld: int = 16
    artifacts_dir: Path = Path("artifacts")

    @staticmethod
    def from_json(path: Path) -> CampaignJobSpec:
        doc = json.loads(path.read_text(encoding="utf-8"))
        return CampaignJobSpec(
            kind=str(doc.get("kind", "ppo_train_seeds_gate")),
            checkpoint=doc.get("checkpoint"),
            seeds=tuple(int(s) for s in doc.get("seeds", (0, 1, 2))),
            total_env_steps=int(doc.get("total_env_steps", 50_000)),
            nworld=int(doc.get("nworld", 16)),
            artifacts_dir=Path(doc.get("artifacts_dir", "artifacts")),
        )

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "seeds": list(self.seeds),
            "total_env_steps": self.total_env_steps,
            "nworld": self.nworld,
            "artifacts_dir": str(self.artifacts_dir),
        }