"""Synthetic, known-answer checks; execute with python -m for a saved run record."""
import ast
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from effective_models.bluesky_local_rf.evaluation import scores
from effective_models.bluesky_local_rf.features import candidate, future_count, vector
from effective_models.bluesky_local_rf.training.common import perturb


class _Constant:
    def __init__(self, value):
        self.value = value

    def predict(self, x):
        return np.full(len(x), self.value)


def check() -> dict:
    cutoff = 600
    root = {"created_at": datetime(2026, 10, 18, tzinfo=timezone.utc).isoformat(),
            "author_hash": "root-author", "text_chars": 17,
            "replies": [[-1, 1, -1, "other"], [0, 1, -1, "root-author"],
                        [600, 1, -1, "other"], [601, 1, -1, "other"],
                        [259200, 1, -1, "root-author"], [259201, 1, -1, "other"],
                        [500, 2, 3, "other"]]}
    shifted = {"created_at": root["created_at"], "author_hash": "root-author", "text_chars": 17,
        "replies": [[601, 1, -1, "other"], [0, 1, -1, "root-author"],
                    [100, 2, 1, "other"], [700, 1, -1, "other"],
                    [200, 2, 3, "other"], [None, 1, -1, "other"]]}
    deleted = perturb(shifted, 10, "delete")
    old_unmapped = {**shifted, "replies": [list(r) for r in shifted["replies"]
                                        if r[0] is None or r[0] <= 600]}
    package = Path(__file__).resolve().parents[1]
    source_files = list(package.rglob("*.py"))
    forbidden = []
    for path in source_files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import) and any(alias.name == "analysis" or alias.name.startswith("analysis.") for alias in node.names):
                forbidden.append(path.name)
            if isinstance(node, ast.ImportFrom) and node.module and (node.module == "analysis" or node.module.startswith("analysis.")):
                forbidden.append(path.name)
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and re.search(r"analysis[/\\].*\.py", node.value):
                forbidden.append(path.name)
    checks = {
        "candidate_zero": candidate([[0, 1, -1, "root-author"]], cutoff),
        "candidate_T": candidate([[600, 1, -1, "root-author"]], cutoff),
        "candidate_T_plus_1_false": not candidate([[601, 1, -1, "other"]], cutoff),
        "candidate_negative_false": not candidate([[-1, 1, -1, "other"]], cutoff),
        "target_boundaries_and_self": future_count(root["replies"], cutoff) == 2,
        "features_exclude_invalid_parent_chain": vector(root, 10) == (1.0, 1.0, 1.0, 1.0, 1.0, 600.0, 1.0, 17.0),
        "scores_three_seed_mean": np.array_equal(scores([_Constant(1), _Constant(2), _Constant(3)], np.zeros((2, 8))), np.array([2., 2.])),
        "delete_remaps_observable_parent": vector(shifted, 10) == vector(deleted, 10),
        "deleted_future_parent_stays_missing": deleted["replies"][2][2] >= len(deleted["replies"]),
        "missing_offset_row_preserved": deleted["replies"][3][0] is None,
        "old_unmapped_deletion_detected": vector(shifted, 10) != vector(old_unmapped, 10),
        "package_has_no_analysis_python_import": not forbidden,
    }
    # A self reply belongs in n_self, never n_other; a child whose parent is
    # after T is excluded even if the child timestamp itself is observable.
    return {"passed": all(checks.values()), "checks": checks, "source_files_scanned": len(source_files)}


if __name__ == "__main__":
    from effective_models.bluesky_local_rf.training.common import run
    raise SystemExit(run("unit"))
