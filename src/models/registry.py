"""Minimal file-based model registry: every pipeline run gets a versioned folder with the fitted
models and a metadata.json recording code version, config hash, data hash and metrics."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib

from src.utils import save_json


def new_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def save_run(models_dir: str | Path, run_id: str, models: dict[str, Any], metadata: dict) -> Path:
    run_dir = Path(models_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    for name, obj in models.items():
        joblib.dump(obj, run_dir / f"{name}.joblib", compress=3)  # zlib: random forest 74 MB -> a fraction
    save_json({**metadata, "run_id": run_id, "artifacts": sorted(models)}, run_dir / "metadata.json")
    save_json({"run_id": run_id, "path": str(run_dir)}, Path(models_dir) / "latest.json")
    return run_dir


def load_latest(models_dir: str | Path) -> tuple[dict, Path] | None:
    pointer = Path(models_dir) / "latest.json"
    if not pointer.exists():
        return None
    run_dir = Path(json.loads(pointer.read_text())["path"])
    return json.loads((run_dir / "metadata.json").read_text()), run_dir


def load_model(run_dir: str | Path, name: str) -> Any:
    return joblib.load(Path(run_dir) / f"{name}.joblib")


def list_runs(models_dir: str | Path) -> list[dict]:
    runs = []
    for meta in sorted(Path(models_dir).glob("*/metadata.json"), reverse=True):
        runs.append(json.loads(meta.read_text()))
    return runs
