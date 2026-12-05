"""实验追踪（SPEC §8.5）：MLflow 可用时写 MLflow，否则写本地 tracking.json。MLflow 只存元数据（FR-TRAIN-05）。"""

from __future__ import annotations

import json
import os
from pathlib import Path


class LocalTracker:
    def __init__(self, run_dir: Path, run_id: str) -> None:
        self.path = Path(run_dir) / "tracking.json"
        self.run_id = f"local-{run_id}"
        self.data: dict = {"run_id": self.run_id, "params": {}, "metrics": {}, "tags": {}, "artifacts": []}

    def _flush(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=2, default=str), encoding="utf-8")

    def log_params(self, params: dict) -> None:
        self.data["params"].update({k: str(v) for k, v in params.items()})
        self._flush()

    def log_metrics(self, metrics: dict, step: int | None = None) -> None:
        for k, v in metrics.items():
            if isinstance(v, (int, float)):
                self.data["metrics"].setdefault(k, []).append({"step": step, "value": float(v)})
        self._flush()

    def set_tags(self, tags: dict) -> None:
        self.data["tags"].update(tags)
        self._flush()

    def log_artifact(self, path: str) -> None:
        self.data["artifacts"].append(str(path))
        self._flush()

    def end(self, status: str = "FINISHED") -> None:
        self.data["status"] = status
        self._flush()


class MlflowTracker:  # pragma: no cover - 需要 MLflow 服务
    def __init__(self, experiment: str, run_name: str) -> None:
        import mlflow  # noqa: PLC0415

        self.mlflow = mlflow
        mlflow.set_experiment(experiment)
        self.run = mlflow.start_run(run_name=run_name)
        self.run_id = self.run.info.run_id

    def log_params(self, params):
        self.mlflow.log_params({k: str(v)[:500] for k, v in params.items()})

    def log_metrics(self, metrics, step=None):
        self.mlflow.log_metrics({k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}, step=step)

    def set_tags(self, tags):
        self.mlflow.set_tags(tags)

    def log_artifact(self, path):
        self.mlflow.log_artifact(str(path))

    def end(self, status="FINISHED"):
        self.mlflow.end_run(status=status)


def make_tracker(run_dir: Path, run_id: str, experiment: str, run_name: str):
    if os.environ.get("MLFLOW_TRACKING_URI"):
        try:
            return MlflowTracker(experiment, run_name)
        except ImportError:
            pass
    return LocalTracker(run_dir, run_id)
