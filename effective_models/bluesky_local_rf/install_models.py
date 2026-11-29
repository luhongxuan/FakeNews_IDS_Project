"""Install the fixed reference-gated full run without retraining it."""
from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from effective_models.bluesky_local_rf import config

SOURCE_NAME = "20261127_083251_094507_full"
SOURCE = config.HERE / "experiments" / SOURCE_NAME
ARTIFACTS = config.HERE / "artifacts"
MANIFEST = config.HERE / "model_manifest.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def install() -> dict:
    source_record_path = SOURCE / "run_record.json"
    source_record = json.loads(source_record_path.read_text(encoding="utf-8"))
    if source_record.get("status") != "complete" or source_record.get("reference_gates") is not True:
        raise RuntimeError("SourceRunIncomplete")
    gates = source_record.get("gates", {})
    for name in ("1_load", "2_features", "3_counts", "4_reproduction", "7_scan"):
        if gates.get(name, {}).get("passed") is not True:
            raise RuntimeError("SourceGateFailed")
    for name in ("5_leakage", "6_roundtrip_refit"):
        if any(gates.get(name, {}).get(str(t), {}).get("passed") is not True for t in config.CUTOFFS):
            raise RuntimeError("SourceGateFailed")
    models = {}
    verified = []
    for t in config.CUTOFFS:
        entry = source_record["models"][str(t)]
        source = SOURCE / "models" / f"bluesky_local_rf_T{t}.joblib"
        if source.resolve() != Path(entry["path"]).resolve() or sha256(source) != entry["sha256"]:
            raise RuntimeError("SourceModelHashMismatch")
        status = "reproduced_exploratory_study" if t in (10, 30) else "not_evaluated"
        models[str(t)] = {"filename": source.name, "sha256": entry["sha256"],
                          "evaluation_status": status}
        verified.append(source)
    manifest = {"scorer_id": "bluesky_local_rf", "source_run": SOURCE_NAME,
                "source_run_record_sha256": sha256(source_record_path),
                "versions": source_record["versions"], "models": models}
    ARTIFACTS.mkdir(exist_ok=True)
    for source in verified:
        destination = ARTIFACTS / source.name
        if destination.exists():
            if sha256(destination) != sha256(source):
                raise RuntimeError("InstalledModelDiffers")
        else:
            shutil.copy2(source, destination)
            if sha256(destination) != sha256(source):
                raise RuntimeError("InstalledModelCopyMismatch")
    encoded = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    if MANIFEST.exists() and MANIFEST.read_bytes() != encoded:
        raise RuntimeError("ExistingManifestDiffers")
    if not MANIFEST.exists():
        with MANIFEST.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(encoded.decode("utf-8"))
    return {"manifest_sha256": sha256(MANIFEST), "models": len(models),
            "source_run_record_sha256": manifest["source_run_record_sha256"]}


def main() -> int:
    started = datetime.now(timezone.utc)
    out = config.HERE / "experiments" / f"{started:%Y%m%d_%H%M%S_%f}_system"
    out.mkdir(parents=True, exist_ok=False)
    path = out / "run_record.json"
    record = {"started_at": started.isoformat(), "completed_at": None, "status": "running",
              "stage": "model_install", "source_run": str(SOURCE.resolve()), "results": {}, "failure": None}
    print(f"START model installation output directory: {out.resolve()}", flush=True)
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    try:
        print("[1/3] checking source record, gates and six model hashes", flush=True)
        record["results"] = install()
        print("[2/3] confirming installed artifact and manifest hashes", flush=True)
        record["model_manifest_sha256"] = sha256(MANIFEST)
        record["outputs"] = [{"path": str(MANIFEST.resolve()), "sha256": sha256(MANIFEST)}] + [
            {"path": str((ARTIFACTS / f"bluesky_local_rf_T{t}.joblib").resolve()),
             "sha256": sha256(ARTIFACTS / f"bluesky_local_rf_T{t}.joblib")} for t in config.CUTOFFS]
        print("[3/3] writing installation result", flush=True)
        record["status"] = "complete"
        record["completed_at"] = datetime.now(timezone.utc).isoformat()
        path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(f"SUCCESS {out.resolve()}", flush=True)
        return 0
    except Exception as error:
        record["status"] = "failed"
        record["completed_at"] = datetime.now(timezone.utc).isoformat()
        record["failure"] = type(error).__name__ if not isinstance(error, RuntimeError) else str(error)
        path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(f"FAILURE {out.resolve()} {record['failure']}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
