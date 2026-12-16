"""Does the evolved evaluator reward anything beyond length? Development data only: no LLM calls, no test data.

PYTHONPATH=templates/problem .venv/bin/python -m helpsteer_problem.length_control runs/hs-mem*-r*
Needs the sandbox and data/helpsteer, i.e. Great Lakes. For each run's selected program it re-extracts the development
features and compares length-only, evolved, and evolved + length (the length-only model's two log word counts) on the
final-selection folds; then it refits on all development rows to see whether each feature keeps its sign once length
is in the model. The evolved column must reproduce the run's final-selection score, which checks the whole pipeline.
"""
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from evolve_harness.storage.records import digest
from helpsteer_problem.analyze import reduction
from helpsteer_problem.problem import REFERENCE_NAMES, development, extract, fit, predict, rmse, splits, table


def cv_rmse(X, y, groups, seeds):
    """Pooled out-of-fold RMSE over prompt-grouped folds, as the search evaluator computes it."""
    truth, prediction = [], []
    for seed in seeds:
        for train, validation in splits(groups, seed):
            prediction.append(predict(fit(X[train], y[train]), X[validation]))
            truth.append(y[validation])
    return rmse(np.concatenate(truth), np.concatenate(prediction))


def compare(names, X, y, length, groups, seeds):
    both = np.column_stack([X, length])
    loss = {"length_only": cv_rmse(length, y, groups, seeds), "evolved": cv_rmse(X, y, groups, seeds),
            "evolved_plus_length": cv_rmse(both, y, groups, seeds)}
    alone, controlled = fit(X, y)[2][1:], fit(both, y)[2][1:]
    return {"cv_rmse": loss,
            "reduction_pct": {key: 100 * (1 - value / loss["length_only"]) for key, value in loss.items()
                              if key != "length_only"},
            "coefficients": {name: {"alone": float(a), "with_length": float(c)}
                             for name, a, c in zip(names, alone, controlled)},
            "length_coefficients": dict(zip(REFERENCE_NAMES, map(float, controlled[len(names):])))}


def main(paths):
    cache, results = {}, {}
    for run in map(Path, paths):
        selection = json.loads((run / "selection.json").read_text())
        manifest = json.loads((run / selection["manifest_file"]).read_text())
        settings = manifest["problem_settings"]
        code = (run / "selected_policy.py").read_text()
        if digest(code) != selection["code_sha256"]:
            raise ValueError(f"{run}: selected_policy.py does not match selection.json")
        key = (settings["helpsteer_data"], settings["helpsteer_dev_prompts"])
        if key not in cache:
            rows, groups = development(*key)
            cache[key] = (*table(rows), groups)
        records, y, length, groups = cache[key]
        names, X = extract(code, records, settings["helpsteer_workers"])
        result = results[run.name] = compare(names, X, y, length, groups, manifest["final_selection_seeds"])
        change = result["reduction_pct"]
        print(f"{run.name}: RMSE reduction vs length-only {change['evolved']:.3f}% "
              f"(final selection recorded {reduction(selection['combined_score']):.3f}%), "
              f"{change['evolved_plus_length']:.3f}% with length added")
    recurring = defaultdict(list)
    for result in results.values():
        for name, pair in result["coefficients"].items():
            recurring[name].append(pair)
    summary = {}
    print(f"{'feature in >= 3 runs':36} runs  same sign  mean coefficient alone -> with length")
    for name, pairs in sorted(recurring.items(), key=lambda item: -len(item[1])):
        if len(pairs) >= 3:
            summary[name] = {"runs": len(pairs), "same_sign": sum((p["alone"] > 0) == (p["with_length"] > 0) for p in pairs),
                             "alone": statistics.fmean(p["alone"] for p in pairs),
                             "with_length": statistics.fmean(p["with_length"] for p in pairs)}
            print(f"{name:36} {len(pairs):4} {summary[name]['same_sign']:10}  "
                  f"{summary[name]['alone']:+.3f} -> {summary[name]['with_length']:+.3f}")
    output = Path(paths[0]).parent / "length_control.json"
    output.write_text(json.dumps({"runs": results, "recurring_features": summary}, indent=2))
    print(f"Saved {output}")


if __name__ == "__main__":
    # Synthetic check: a cue that matters beyond length keeps its sign, and adding length helps when X lacks it.
    rng = np.random.default_rng(0)
    groups, length = np.repeat(np.arange(300), 2), rng.normal(size=(600, 2))
    bullets = rng.normal(size=(600, 1)) + length[:, :1]
    y = length[:, 0] + 0.5 * bullets[:, 0] + rng.normal(size=600)
    check = compare(["bullets"], bullets, y, length, groups, [1, 2])
    assert check["coefficients"]["bullets"]["with_length"] > 0
    assert check["reduction_pct"]["evolved_plus_length"] > check["reduction_pct"]["evolved"]
    if sys.argv[1:]:
        main(sys.argv[1:])
