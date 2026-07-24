"""Run directories, raw-output persistence and the merged results.json.

Ground rule: raw model outputs are never overwritten between runs. Every run
gets its own UTC-timestamped directory under results/raw/, and results.json is
a merge keyed by task so re-running one task never clobbers another's numbers.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import config as C


def utc_stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def new_run_dir(task: str) -> Path:
    """A fresh, timestamped raw-output directory for one task run."""
    d = C.RAW_DIR / f"{task}_{utc_stamp()}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_run_manifest(run_dir: Path, manifest: C.RunManifest) -> None:
    (run_dir / "manifest.json").write_text(
        json.dumps(asdict(manifest), indent=2), encoding="utf-8"
    )


def save_raw(run_dir: Path, name: str, payload: Any) -> Path:
    """Persist one raw artefact (model output, transcript, per-item record).
    JSON when serialisable, plain text otherwise."""
    if isinstance(payload, (dict, list)):
        path = run_dir / f"{name}.json"
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    else:
        path = run_dir / f"{name}.txt"
        path.write_text(str(payload), encoding="utf-8")
    return path


def update_results(task: str, summary: dict) -> Path:
    """Merge one task's summary into results/results.json under its task key.
    Reading and writing the whole file each time keeps it a single machine
    readable artefact without a task ever overwriting another's section."""
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = C.RESULTS_DIR / "results.json"
    data: dict = {}
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            data = {}
    data[task] = {"updated_utc": utc_stamp(), **summary}
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
