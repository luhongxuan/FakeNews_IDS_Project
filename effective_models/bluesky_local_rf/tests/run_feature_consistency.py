"""Foreground acceptance 2: all fixed training rows through the live adapter."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

from effective_models.bluesky_local_rf import config
from effective_models.bluesky_local_rf.features import vector
from effective_models.bluesky_local_rf.live import live_features
from effective_models.bluesky_local_rf.training.common import load_roots, training_rows, verify_inputs


def _rebuild(row: dict) -> dict:
    start = datetime.fromisoformat(row["created_at"].replace("Z", "+00:00"))
    branches = []
    for offset, _depth, _parent, author in row["replies"]:
        record = {} if offset is None else {"createdAt": (start + timedelta(seconds=offset)).isoformat()}
        branches.append({"post": {"record": record, "author": {"did": author}}, "replies": []})
    root = {"post": {"record": {"text": "x" * row["text_chars"]},
                     "author": {"did": row["author_hash"]}}, "replies": []}
    for index, reply in enumerate(row["replies"]):
        parent = reply[2]
        if parent == -1:
            root["replies"].append(branches[index])
        elif 0 <= parent < index:
            branches[parent]["replies"].append(branches[index])
        else:
            raise RuntimeError("UnreconstructableParentOrder")
    order = []
    by_identity = {id(branch): i for i, branch in enumerate(branches)}
    def walk(node):
        for child in node["replies"]:
            order.append(by_identity[id(child)])
            walk(child)
    walk(root)
    if order != list(range(len(branches))):
        raise RuntimeError("UnreconstructableDepthFirstOrder")
    return {"thread": root}


def main() -> int:
    started = datetime.now(timezone.utc)
    out = config.HERE / "experiments" / f"{started:%Y%m%d_%H%M%S_%f}_system"
    out.mkdir(parents=True, exist_ok=False)
    path = out / "run_record.json"
    source_paths = [Path(__file__).resolve(), config.HERE / "live.py",
                    config.HERE / "features/__init__.py", config.HERE / "config.py",
                    config.HERE / "training/common.py", config.ROOT / "triage_pipeline/core.py"]
    manifest_path = config.HERE / "model_manifest.json"
    record = {"started_at": started.isoformat(), "completed_at": None, "status": "running",
              "stage": "acceptance_2", "inputs": {}, "source_sha256": {
                  str(source.resolve()): hashlib.sha256(source.read_bytes()).hexdigest() for source in source_paths},
              "model_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
              "results": {}, "failure": None, "outputs": []}
    print(f"START feature consistency output directory: {out.resolve()}", flush=True)
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    try:
        print("[1/3] verifying protected inputs and loading fixed rows", flush=True)
        record["inputs"] = verify_inputs()
        roots = load_roots()
        mismatch = Counter()
        for completed, cutoff in enumerate(config.CUTOFFS, 1):
            print(f"[2/3] T{cutoff} training rows {completed}/6", flush=True)
            rows = training_rows(roots, cutoff)
            for index, row in enumerate(rows, 1):
                live_ok, actual = live_features(_rebuild(row), row["created_at"], cutoff)
                expected = vector(row, cutoff)
                if not live_ok:
                    mismatch[f"T{cutoff}.not_scoreable"] += 1
                elif actual != expected:
                    for feature, observed, wanted in zip(config.FEATURE_NAMES, actual, expected):
                        if observed != wanted:
                            mismatch[f"T{cutoff}.{feature}"] += 1
                if index % 1000 == 0 or index == len(rows):
                    print(f"    checked {index}/{len(rows)}", flush=True)
            record["results"][str(cutoff)] = {"rows_checked": len(rows)}
            path.write_text(json.dumps(record, indent=2), encoding="utf-8")
            if mismatch:
                raise RuntimeError("LiveFeatureMismatch")
        record["results"]["mismatch_counts"] = dict(mismatch)
        print("[3/3] writing exact-match result", flush=True)
        record["status"] = "complete"
        record["completed_at"] = datetime.now(timezone.utc).isoformat()
        record["outputs"] = [{"path": str(path.resolve())}]
        path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(f"SUCCESS {out.resolve()}", flush=True)
        return 0
    except Exception as error:
        record["status"] = "failed"
        record["completed_at"] = datetime.now(timezone.utc).isoformat()
        record["results"]["mismatch_counts"] = dict(mismatch) if "mismatch" in locals() else {}
        record["failure"] = str(error) if isinstance(error, RuntimeError) else type(error).__name__
        record["outputs"] = [{"path": str(path.resolve())}]
        path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(f"FAILURE {out.resolve()} {record['failure']}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
