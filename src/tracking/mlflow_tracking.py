"""MLflow helpers for training runs and historical report backfills."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRACKING_URI = os.environ.get(
    "MLFLOW_TRACKING_URI", f"sqlite:///{(PROJECT_ROOT / 'mlruns.db').as_posix()}"
)
DEFAULT_EXPERIMENT = os.environ.get("MLFLOW_EXPERIMENT_NAME", "network-ids-ai")


def _mlflow():
    try:
        import mlflow
    except ImportError as exc:
        raise RuntimeError(
            "MLflow is required. Install dependencies with `pip install mlflow`."
        ) from exc
    return mlflow


def configure(tracking_uri: str = DEFAULT_TRACKING_URI, experiment: str = DEFAULT_EXPERIMENT):
    mlflow = _mlflow()
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    return mlflow


def _safe_name(value: Any) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))[:250]


def _flatten_scalars(value: Any, prefix: str = "") -> tuple[dict[str, Any], dict[str, float]]:
    params: dict[str, Any] = {}
    metrics: dict[str, float] = {}
    if isinstance(value, dict):
        for key, child in value.items():
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            child_params, child_metrics = _flatten_scalars(child, child_prefix)
            params.update(child_params)
            metrics.update(child_metrics)
    elif isinstance(value, list):
        if value and all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in value):
            metrics[prefix] = float(sum(value) / len(value))
        elif prefix:
            params[prefix] = json.dumps(value, sort_keys=True)
    elif isinstance(value, bool):
        params[prefix] = str(value)
    elif isinstance(value, (int, float)) and math.isfinite(float(value)):
        metrics[prefix] = float(value)
    elif value is not None and prefix:
        params[prefix] = str(value)
    return params, metrics


def _log_params_and_metrics(mlflow, report: dict[str, Any]) -> None:
    parameter_values = report.get("parameters", {})
    params, _ = _flatten_scalars(parameter_values, "parameters")
    _, metrics = _flatten_scalars(
        {key: value for key, value in report.items() if key != "parameters"}
    )
    for key, value in params.items():
        mlflow.log_param(_safe_name(key), value)
    for key, value in metrics.items():
        mlflow.log_metric(_safe_name(key), value)


def _candidate_artifacts(report_path: Path, report: dict[str, Any]) -> list[Path]:
    candidates: list[Path] = [report_path]
    model_file = report.get("model_file")
    if model_file:
        candidates.append(Path(model_file))
    model_name = str(report.get("model_type", report_path.stem)).lower()
    model_dir = PROJECT_ROOT / "models"
    for model_path in model_dir.glob("*"):
        if model_path.is_file() and any(token in model_path.stem.lower() for token in model_name.replace("(", " ").split() if len(token) > 3):
            candidates.append(model_path)
    candidates.extend(path for path in (PROJECT_ROOT / "results").rglob("*") if path.suffix.lower() in {".png", ".jpg", ".csv"})
    unique: list[Path] = []
    for path in candidates:
        path = path if path.is_absolute() else PROJECT_ROOT / path
        if path.exists() and path.is_file() and path not in unique:
            unique.append(path)
    return unique


def log_report_run(report_path: str | Path, run_name: str | None = None, tracking_uri: str = DEFAULT_TRACKING_URI, experiment: str = DEFAULT_EXPERIMENT) -> str:
    """Backfill one JSON report and related model/figure artifacts into MLflow."""
    report_path = Path(report_path).resolve()
    with report_path.open("r", encoding="utf-8") as handle:
        report = json.load(handle)
    mlflow = configure(tracking_uri, experiment)
    name = run_name or report_path.stem
    with mlflow.start_run(run_name=name, tags={"source": "historical_backfill", "report": str(report_path.relative_to(PROJECT_ROOT))}):
        _log_params_and_metrics(mlflow, report)
        for artifact in _candidate_artifacts(report_path, report):
            mlflow.log_artifact(str(artifact), artifact_path="reports" if artifact == report_path else "artifacts")
        return mlflow.active_run().info.run_id


@contextmanager
def start_run(run_name: str, params: dict[str, Any] | None = None, tracking_uri: str = DEFAULT_TRACKING_URI, experiment: str = DEFAULT_EXPERIMENT) -> Iterator[Any]:
    """Start a future training run and return the active MLflow module."""
    mlflow = configure(tracking_uri, experiment)
    with mlflow.start_run(run_name=run_name):
        if params:
            for key, value in params.items():
                mlflow.log_param(_safe_name(key), value)
        yield mlflow


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill Network-IDS-AI JSON reports into MLflow.")
    parser.add_argument("--tracking-uri", default=DEFAULT_TRACKING_URI)
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    parser.add_argument("--reports-dir", type=Path, default=PROJECT_ROOT / "results" / "model_training")
    args = parser.parse_args()
    reports = sorted(args.reports_dir.glob("*.json"))
    if not reports:
        raise SystemExit(f"No JSON reports found in {args.reports_dir}")
    for report in reports:
        run_id = log_report_run(report, tracking_uri=args.tracking_uri, experiment=args.experiment)
        print(f"Logged {report.name}: {run_id}")
    print(f"Backfilled {len(reports)} reports into experiment '{args.experiment}'.")


if __name__ == "__main__":
    main()
