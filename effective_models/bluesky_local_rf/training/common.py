"""Shared unit, smoke and full execution for the fixed local RF."""
from __future__ import annotations

import hashlib
import json
import platform
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestRegressor

from effective_models.bluesky_local_rf import config
from effective_models.bluesky_local_rf.evaluation import scores
from effective_models.bluesky_local_rf.features import candidate, future_count, vector


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_inputs() -> dict:
    manifest = json.loads(config.HASHES.read_text(encoding="utf-8"))
    checked = {}
    for relative, expected in manifest.items():
        path = config.ROOT / relative
        actual = sha256(path)
        if actual != expected:
            raise RuntimeError("InputHashMismatch")
        checked[relative] = {"path": str(path.resolve()), "sha256": actual}
    checked["manifest"] = {"path": str(config.HASHES.resolve()), "sha256": sha256(config.HASHES)}
    return checked


def load_roots() -> list[dict]:
    posts, threads = {}, {}
    for name in config.RUN_NAMES:
        run = config.RUNS / name
        with (run / "posts_raw.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                item = json.loads(line)
                posts.setdefault(item["uri"], item)
        with (run / "threads.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                item = json.loads(line)
                threads.setdefault(item["uri"], item)
    return [{"uri": uri, "created_at": post["created_at"], "author_hash": post["author_hash"],
             "text_chars": post["text_chars"], "replies": threads.get(uri, {}).get("replies", [])}
            for uri, post in posts.items()]


def training_rows(roots: list[dict], cutoff: int) -> list[dict]:
    return [row for row in roots if row["created_at"][:10] <= config.DEVELOPMENT_END
            and candidate(row["replies"], cutoff * 60)]


def fit(rows: list[dict], cutoff: int, seeds: tuple[int, ...], trees: int) -> dict:
    x = np.asarray([vector(row, cutoff) for row in rows], dtype=float)
    y = np.log1p([future_count(row["replies"], cutoff * 60) for row in rows])
    if x.shape != (len(rows), 8) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise RuntimeError("InvalidTrainingArray")
    estimators = []
    for completed, seed in enumerate(seeds, 1):
        print(f"    seed {completed}/{len(seeds)}", flush=True)
        model = RandomForestRegressor(**(config.RF_PARAMS | {"n_estimators": trees}), random_state=seed)
        model.fit(x, y)
        estimators.append(model)
    return {"estimators": estimators, "x": x, "y": y}


def _source_hashes() -> dict:
    paths = [config.HERE / "config.py", config.HERE / "features/__init__.py",
             config.HERE / "evaluation/__init__.py", config.HERE / "training/common.py",
             config.HERE / "training/run_smoke.py", config.HERE / "training/run_full.py",
             config.HERE / "tests/test_model.py"]
    return {str(path.resolve()): sha256(path) for path in paths}


def _save_record(path: Path, record: dict) -> None:
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def _scan_outputs(out: Path, roots: list[dict]) -> dict:
    # Output contains aggregate numbers and paths only. Check both patterns and exact identifiers.
    forbidden = {r["uri"] for r in roots} | {r["author_hash"] for r in roots}
    for path in out.rglob("*"):
        if not path.is_file() or path.suffix == ".joblib":
            continue
        data = path.read_text(encoding="utf-8")
        if re.search(r"at://|did:|https?://|@[A-Za-z0-9_.-]+", data, flags=re.I):
            raise RuntimeError("OutputPrivacyPattern")
        if any(token and token in data for token in forbidden):
            raise RuntimeError("OutputPrivacyIdentifier")
    return {"passed": True, "scanned_files": sum(p.is_file() and p.suffix != ".joblib" for p in out.rglob("*"))}


def perturb(row: dict, cutoff: int, kind: str) -> dict:
    original = row["replies"]
    limit = cutoff * 60
    if kind == "change":
        replies = [list(r) for r in original]
        for r in replies:
            if r[0] is not None and r[0] > limit:
                r[0] += 11
                r[1] += 1
                r[3] = "changed_future_author"
    elif kind == "delete":
        kept = [i for i, r in enumerate(original) if r[0] is None or r[0] <= limit]
        remap = {old: new for new, old in enumerate(kept)}
        replies = []
        for old in kept:
            r = list(original[old])
            if r[2] != -1:
                r[2] = remap.get(r[2], len(kept) + r[2])
            replies.append(r)
    elif kind == "add":
        replies = [list(r) for r in original]
        replies.append([limit + 1, 1, -1, "new_future_author"])
    else:
        raise ValueError("UnknownPerturbation")
    return {**row, "replies": replies}


def _leakage(rows: list[dict], bundle: dict, cutoff: int) -> dict:
    if not rows:
        raise RuntimeError("EmptyLeakageSample")
    before = np.asarray([vector(row, cutoff) for row in rows], dtype=float)
    original_scores = scores(bundle["estimators"], before)
    results = {}
    for kind in ("change", "delete", "add"):
        after = np.asarray([vector(perturb(row, cutoff, kind), cutoff) for row in rows], dtype=float)
        changed_features = int(np.count_nonzero(np.any(before != after, axis=1)))
        changed_scores = int(np.count_nonzero(original_scores != scores(bundle["estimators"], after)))
        results[kind] = {"rows_checked": len(rows), "feature_changed_rows": changed_features,
                         "score_changed_rows": changed_scores,
                         "passed": changed_features == 0 and changed_scores == 0}
    return {"passed": all(r["passed"] for r in results.values()), "rows_checked": len(rows),
            "mutations": results}


def _metadata(rows: list[dict], cutoff: int, estimators: list, record: dict) -> dict:
    return {"estimators": estimators, "feature_names": config.FEATURE_NAMES,
            "cutoff_minutes": cutoff, "score_scale": "log1p",
            "target_definition": config.TARGET_DEFINITION, "training_rows": len(rows),
            "training_date_range": [min(r["created_at"][:10] for r in rows),
                                    max(r["created_at"][:10] for r in rows)],
            "versions": record["versions"], "input_sha256": record["inputs"],
            "plan_sha256": record["inputs"][config.PLAN.relative_to(config.ROOT).as_posix()]["sha256"],
            "evaluation_status": "not_evaluated"}


def _inventory(out: Path, record_path: Path) -> list[dict]:
    return [{"path": str(p.resolve()), "sha256": sha256(p)} for p in out.rglob("*")
            if p.is_file() and p != record_path]


def _save_and_check(out: Path, record: dict, cutoff: int, bundle: dict,
                    x: np.ndarray, y: np.ndarray, seeds: tuple[int, ...], trees: int,
                    *, smoke: bool = False) -> None:
    model_dir = out / "models"
    model_dir.mkdir(exist_ok=True)
    filename = f"bluesky_local_rf_T{cutoff}{'_smoke' if smoke else ''}.joblib"
    path = model_dir / filename
    joblib.dump(bundle, path)
    loaded = joblib.load(path)
    original_scores = scores(bundle["estimators"], x)
    roundtrip = np.array_equal(original_scores, scores(loaded["estimators"], x))
    if not roundtrip:
        raise RuntimeError("Gate6RoundtripFailed")
    repeat = []
    for completed, seed in enumerate(seeds, 1):
        print(f"    refit seed {completed}/{len(seeds)} T{cutoff}", flush=True)
        model = RandomForestRegressor(**(config.RF_PARAMS | {"n_estimators": trees}), random_state=seed)
        model.fit(x, y)
        repeat.append(model)
    refit = np.array_equal(original_scores, scores(repeat, x))
    record["gates"].setdefault("6_roundtrip_refit", {})[str(cutoff)] = {
        "passed": bool(roundtrip and refit), "rows_checked": len(x),
        "seeds_refit": list(seeds), "roundtrip_equal": bool(roundtrip), "refit_equal": bool(refit)}
    if not refit:
        raise RuntimeError("Gate6RefitFailed")
    record["models"][str(cutoff)] = {"path": str(path.resolve()), "sha256": sha256(path)}


def run(mode: str, reference=None, extra_source_hashes: dict | None = None) -> int:
    now = datetime.now(timezone.utc)
    out = config.HERE / "experiments" / f"{now:%Y%m%d_%H%M%S_%f}_{mode}"
    out.mkdir(parents=True, exist_ok=False)
    record_path = out / "run_record.json"
    record = {"started_at": now.isoformat(), "completed_at": None, "status": "running",
              "mode": mode, "reference_gates": reference is not None,
              "configuration": {"cutoffs": list(config.CUTOFFS), "seeds": list(config.SEEDS),
                 "rf": config.RF_PARAMS, "target": config.TARGET_DEFINITION},
              "versions": {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                 "numpy": np.__version__, "joblib": joblib.__version__},
              "inputs": {}, "source_sha256": {},
              "split": "development<=2026-10-28; backward and forward evaluation only at T10/T30",
              "cutoff_minutes": list(config.CUTOFFS), "seeds": list(config.SEEDS),
              "training_rows": {}, "gates": {}, "metrics": {}, "models": {}, "outputs": [],
              "limitations": ["Exploratory study reproduction; not independent evidence", "Log1p scores are uncalibrated"],
              "failure": None}
    print(f"START {mode} output directory: {out.resolve()}", flush=True)
    _save_record(record_path, record)
    start = time.monotonic()
    roots = None
    try:
        print("[1/7] verifying 18 protected input hashes", flush=True)
        record["inputs"] = verify_inputs()
        record["source_sha256"] = _source_hashes() | (extra_source_hashes or {})
        _save_record(record_path, record)
        if mode == "unit":
            print("[2/7] synthetic known-answer unit checks", flush=True)
            from effective_models.bluesky_local_rf.tests.test_model import check
            record["gates"]["unit"] = check()
            if not record["gates"]["unit"]["passed"]:
                raise RuntimeError("UnitGateFailed")
        elif mode in ("smoke", "full"):
            print("[2/7] loading roots and reference checks", flush=True)
            roots = load_roots()
            evaluation = None
            if reference is not None:
                h2, protocol = reference.references()
                record["gates"]["1_load"] = reference.gate_load(roots, h2)
                if not record["gates"]["1_load"]["passed"]:
                    raise RuntimeError("Gate1LoadFailed")
                evaluation = reference.evaluation_rows(protocol)
                record["gates"]["2_features"] = reference.gate_features(roots, evaluation, h2)
                if not record["gates"]["2_features"]["passed"]:
                    raise RuntimeError("Gate2FeaturesFailed")
            counts = {str(t): len(training_rows(roots, t)) for t in config.CUTOFFS}
            record["training_rows"] = counts
            record["gates"]["3_counts"] = {"passed": counts == {str(k): v for k, v in config.EXPECTED_COUNTS.items()},
                "actual": counts, "expected": config.EXPECTED_COUNTS}
            if not record["gates"]["3_counts"]["passed"]:
                raise RuntimeError("Gate3CountsFailed")
            _save_record(record_path, record)
            if mode == "smoke":
                print("[3/7] fitting bounded T10 smoke forest", flush=True)
                rows = training_rows(roots, 10)[:128]
                fitted = fit(rows, 10, config.SEEDS[:1], 8)
                bundle = _metadata(rows, 10, fitted["estimators"], record)
                predictions = scores(bundle["estimators"], fitted["x"])
                record["metrics"]["smoke"] = {"rows": len(rows), "trees": 8, "seeds": 1,
                    "finite_predictions": bool(np.isfinite(predictions).all()),
                    "prediction_shape": list(predictions.shape)}
                if not record["metrics"]["smoke"]["finite_predictions"]:
                    raise RuntimeError("SmokePredictionFailed")
                print("[4/7] checking T10 smoke cutoff perturbations", flush=True)
                record["gates"]["5_leakage"] = {"scope": "smoke_T10_128_rows",
                    "10": _leakage(rows, bundle, 10)}
                if not record["gates"]["5_leakage"]["10"]["passed"]:
                    raise RuntimeError("Gate5LeakageFailed")
                print("[5/7] saving, reloading and refitting smoke model", flush=True)
                _save_and_check(out, record, 10, bundle, fitted["x"], fitted["y"], config.SEEDS[:1], 8, smoke=True)
                _save_record(record_path, record)
                print("[6/7] timing one full-size T10 seed without saving", flush=True)
                full_rows = training_rows(roots, 10)
                timer_start = time.monotonic()
                fit(full_rows, 10, config.SEEDS[:1], 200)
                seconds = time.monotonic() - timer_start
                record["metrics"]["time_estimate"] = {"single_fit_seconds": seconds,
                    "multiplier": 36, "estimated_full_fit_seconds": seconds * 36,
                    "under_10_minutes": seconds * 36 <= 600,
                    "purpose": "timing only; no evaluation, save, or evidence"}
            else:
                print("[3/7] fitting six cutoffs, three fixed seeds each", flush=True)
                bundles, arrays = {}, {}
                for completed, cutoff in enumerate(config.CUTOFFS, 1):
                    print(f"    cutoff {completed}/6 T{cutoff}", flush=True)
                    rows = training_rows(roots, cutoff)
                    fitted = fit(rows, cutoff, config.SEEDS, 200)
                    bundles[cutoff] = _metadata(rows, cutoff, fitted["estimators"], record)
                    arrays[cutoff] = (fitted["x"], fitted["y"])
                    print(f"[4/7] cutoff perturbations T{cutoff}: {len(rows)}/{len(rows)}", flush=True)
                    record["gates"].setdefault("5_leakage", {})[str(cutoff)] = _leakage(rows, bundles[cutoff], cutoff)
                    _save_record(record_path, record)
                    if not record["gates"]["5_leakage"][str(cutoff)]["passed"]:
                        raise RuntimeError("Gate5LeakageFailed")
                if reference is not None:
                    print("[5/7] reproducing four original T10/T30 ratios", flush=True)
                    record["gates"]["4_reproduction"] = reference.gate_reproduction(bundles, evaluation, protocol)
                    _save_record(record_path, record)
                    if not record["gates"]["4_reproduction"]["passed"]:
                        raise RuntimeError("Gate4ReproductionFailed")
                    for cutoff in (10, 30):
                        bundles[cutoff]["evaluation_status"] = "reproduced_exploratory_study"
                print("[6/7] saving, reloading and refitting all six bundles", flush=True)
                for completed, cutoff in enumerate(config.CUTOFFS, 1):
                    print(f"    roundtrip cutoff {completed}/6 T{cutoff}", flush=True)
                    x, y = arrays[cutoff]
                    _save_and_check(out, record, cutoff, bundles[cutoff], x, y, config.SEEDS, 200)
                    _save_record(record_path, record)
        else:
            raise RuntimeError("UnknownMode")
        print("[7/7] final record and output privacy scan", flush=True)
        record["status"] = "complete"
        record["elapsed_seconds"] = time.monotonic() - start
        record["completed_at"] = datetime.now(timezone.utc).isoformat()
        record["outputs"] = _inventory(out, record_path)
        _save_record(record_path, record)
        if roots is not None:
            first_scan = _scan_outputs(out, roots)
            record["gates"]["7_scan"] = first_scan
            _save_record(record_path, record)
            _scan_outputs(out, roots)
        print(f"SUCCESS {out.resolve()}", flush=True)
        return 0
    except Exception as error:
        record["status"] = "failed"
        record["completed_at"] = datetime.now(timezone.utc).isoformat()
        record["failure"] = {"type": type(error).__name__,
                             "code": str(error) if isinstance(error, RuntimeError) else "UnexpectedError"}
        record["elapsed_seconds"] = time.monotonic() - start
        record["outputs"] = _inventory(out, record_path)
        _save_record(record_path, record)
        print(f"FAILURE {out.resolve()} {record['failure']['code']}", flush=True)
        return 1
