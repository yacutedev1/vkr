"""Метаданные RunLog: версия контракта, worker, сценарий."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from g1_task import CONTRACT_VERSION


@dataclass(frozen=True)
class RunMeta:
    contract_version: str = CONTRACT_VERSION
    worker_id: int = -1
    scenario_seed: int = 0
    task: str = ""
    notes: str = ""
    extra: dict[str, Any] | None = None

    def to_npz_fields(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {
            "meta_contract_version": np.array(self.contract_version),
            "meta_worker_id": np.int64(self.worker_id),
            "meta_scenario_seed": np.int64(self.scenario_seed),
            "meta_task": np.array(self.task),
            "meta_notes": np.array(self.notes),
        }
        if self.extra:
            for k, v in self.extra.items():
                out[f"meta_extra_{k}"] = np.array(v)
        return out

    @classmethod
    def from_npz_files(cls, files: list[str], data: Any) -> RunMeta | None:
        if "meta_contract_version" not in files:
            return None
        extra: dict[str, Any] = {}
        for key in files:
            if key.startswith("meta_extra_"):
                val = data[key]
                arr = np.asarray(val)
                extra[key[11:]] = arr.item() if arr.shape == () else arr.tolist()

        def _str(key: str, default: str = "") -> str:
            return str(np.asarray(data[key]).item()) if key in files else default

        def _int(key: str, default: int = 0) -> int:
            return int(np.asarray(data[key]).item()) if key in files else default

        return cls(
            contract_version=_str("meta_contract_version", CONTRACT_VERSION),
            worker_id=_int("meta_worker_id", -1),
            scenario_seed=_int("meta_scenario_seed", 0),
            task=_str("meta_task"),
            notes=_str("meta_notes"),
            extra=extra or None,
        )

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)