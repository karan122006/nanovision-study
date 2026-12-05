"""
Lightweight experiment tracking.

Every run writes two files into its checkpoint directory:

- ``run.json``      what was run: CLI arguments, model and train configs, git
                    commit (and whether the tree had uncommitted changes),
                    library versions, device and start time. Rewritten on
                    resume with a list of every start, so a resumed run keeps
                    its history.
- ``metrics.jsonl`` one JSON line per evaluation: epoch plus every metric the
                    trainer logged. Appended, so it survives resumes.
- ``summary.json``  final results (best accuracy) once training finishes.

With ``backend="mlflow"`` the same parameters and metrics also go to MLflow
(``pip install mlflow``; view with ``mlflow ui``). No other dependency.
"""

from __future__ import annotations

import json
import platform
import subprocess
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any


def _git_state() -> dict[str, Any]:
    def run(*cmd: str) -> str:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()

    try:
        return {"commit": run("git", "rev-parse", "HEAD") or None,
                "dirty": bool(run("git", "status", "--porcelain", "--untracked-files=no"))}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}


def _plain(obj: Any) -> Any:
    if is_dataclass(obj):
        return asdict(obj)
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


class RunTracker:
    def __init__(self, run_dir: str | Path, backend: str = "files",
                 run_name: str | None = None) -> None:
        if backend not in ("files", "mlflow", "none"):
            raise ValueError(f"unknown tracking backend {backend!r}")
        self.backend = backend
        self.run_dir = Path(run_dir)
        self.run_name = run_name or self.run_dir.name
        self._mlflow = None
        if backend == "mlflow":
            import mlflow  # optional dependency
            mlflow.set_experiment("nanovision")
            mlflow.start_run(run_name=self.run_name)
            self._mlflow = mlflow

    # ---- what was run ----
    def log_run(self, args: Any = None, **configs: Any) -> dict[str, Any]:
        if self.backend == "none":
            return {}
        import torch

        self.run_dir.mkdir(parents=True, exist_ok=True)
        path = self.run_dir / "run.json"
        start = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        previous = []
        if path.exists():
            try:
                previous = json.loads(path.read_text(encoding="utf-8")).get("starts", [])
            except (OSError, ValueError):
                previous = []
        manifest = {
            "run_name": self.run_name,
            "starts": previous + [start],
            "args": _plain(vars(args)) if args is not None else {},
            "configs": _plain(configs),
            "git": _git_state(),
            "versions": {"python": platform.python_version(), "torch": torch.__version__},
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        tmp.replace(path)
        if self._mlflow:
            flat = {f"{section}.{k}": v for section, cfg in manifest["configs"].items()
                    if isinstance(cfg, dict) for k, v in cfg.items()}
            flat.update({"git.commit": manifest["git"]["commit"], "git.dirty": manifest["git"]["dirty"]})
            self._mlflow.log_params({k: str(v)[:500] for k, v in flat.items()})
        return manifest

    # ---- what happened ----
    def log_metrics(self, epoch: int, **metrics: float) -> None:
        if self.backend == "none":
            return
        self.run_dir.mkdir(parents=True, exist_ok=True)
        row = {"epoch": epoch, "time": round(time.time(), 1),
               **{k: round(float(v), 6) for k, v in metrics.items()}}
        with open(self.run_dir / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        if self._mlflow:
            self._mlflow.log_metrics({k.replace("@", "_at_"): float(v) for k, v in metrics.items()},
                                     step=epoch)

    def log_summary(self, **summary: float) -> None:
        """Final results of the run (e.g. best accuracy), written to summary.json."""
        if self.backend == "none":
            return
        self.run_dir.mkdir(parents=True, exist_ok=True)
        path = self.run_dir / "summary.json"
        data = {k: round(float(v), 6) for k, v in summary.items()}
        data["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        if self._mlflow:
            self._mlflow.log_metrics({k: float(v) for k, v in summary.items()})

    def close(self) -> None:
        if self._mlflow:
            self._mlflow.end_run()
            self._mlflow = None


def read_metrics(run_dir: str | Path) -> list[dict[str, Any]]:
    """Read a run's metrics.jsonl. A resumed run may repeat epochs; the last row wins."""
    path = Path(run_dir) / "metrics.jsonl"
    if not path.exists():
        return []
    by_epoch: dict[int, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            by_epoch[row["epoch"]] = row
    return [by_epoch[e] for e in sorted(by_epoch)]
