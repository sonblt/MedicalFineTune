from __future__ import annotations

import json
from pathlib import Path


class Tracker:
    """Use MLflow when installed; retain a JSON fallback for CPU-only development."""

    def __init__(self, run_dir: str | Path, experiment: str = "clinical-extraction"):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.experiment = experiment
        self.run = None
        try:
            import mlflow

            mlflow.set_tracking_uri(f"sqlite:///{(self.run_dir / 'mlflow.db').resolve()}")
            mlflow.set_experiment(experiment)
            self.run = mlflow.start_run(run_name=self.run_dir.name)
            self._mlflow = mlflow
        except Exception:  # noqa: BLE001 - tracking must not block local training.
            self._mlflow = None
        self.payload = {"params": {}, "metrics": {}, "tags": {}, "artifacts": []}

    def param(self, key: str, value) -> None:
        self.payload["params"][key] = str(value)
        if self.run:
            self._mlflow.log_param(key, value)

    def metric(self, key: str, value: float) -> None:
        self.payload["metrics"][key] = value
        if self.run:
            self._mlflow.log_metric(key, value)

    def tag(self, key: str, value) -> None:
        self.payload["tags"][key] = str(value)
        if self.run:
            self._mlflow.set_tag(key, value)

    def artifact(self, path: str | Path) -> None:
        path = Path(path)
        self.payload["artifacts"].append(str(path))
        if self.run:
            try:
                self._mlflow.log_artifact(str(path))
            except OSError as exc:
                # Some mounted volumes reject copy2/copy metadata operations even
                # though normal file writes work. Keep the local artifact and the
                # MLflow run rather than converting successful training to failure.
                self.payload.setdefault("warnings", []).append(
                    f"MLflow artifact copy skipped for {path}: {exc}"
                )
                self._mlflow.set_tag("artifact_copy_status", "skipped_filesystem_permission")

    def close(self) -> dict:
        if self.run:
            self.run_id = self.run.info.run_id
            self._mlflow.end_run()
            self.payload["mlflow_run_id"] = self.run_id
        (self.run_dir / "tracking.json").write_text(json.dumps(self.payload, indent=2), encoding="utf-8")
        return self.payload

