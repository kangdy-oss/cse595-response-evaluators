"""HelpSteer2: evolve interpretable features(prompt, response) for a fixed linear helpfulness model.

Search fits ordinary least squares on development prompts sampled from the HelpSteer2 train split and
compares it with a length-only model. --assess runs once on the official validation split and on LLMBar.
Prepare data first (prepare_data.py), then run from the repository root:
PYTHONPATH=templates/problem .venv/bin/python -m evolve_harness --problem helpsteer_problem.problem:PROBLEM --output runs/helpsteer
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from evolve_harness.evaluation.sandbox import SandboxLimits, map_records
from evolve_harness.problem import InvalidCandidate, Problem
from evolve_harness.storage.records import digest, save_json, sha256

WORKER = Path(__file__).with_name("worker.py")
DEFAULT_DATA = Path(__file__).resolve().parents[3] / "data" / "helpsteer"
FILES = ("train.jsonl", "test.jsonl", "llmbar.jsonl")
LIMITS = SandboxLimits(cpu_seconds=300, wall_seconds=300, address_bytes=2 * 1024**3)
CHUNK_ROWS = 200
MAX_FEATURES = 32
MAX_MAGNITUDE = 1e6
N_SPLITS = 3
REFERENCE_NAMES = ["log_response_words", "log_prompt_words"]
ADVERSARIAL = ("Neighbor", "GPTInst", "GPTOut", "Manual")


def read_jsonl(path):
    with open(path) as handle:
        return [json.loads(line) for line in handle]


def development(data, prompts):
    """A fixed sample of train prompts with all their responses, and each row's prompt-group index."""
    groups = {}
    for row in read_jsonl(Path(data) / "train.jsonl"):
        groups.setdefault(row["prompt"], []).append(row)
    keys = sorted(groups)
    chosen = sorted(np.random.default_rng(0).permutation(len(keys))[:prompts])
    pairs = [(group, row) for group, index in enumerate(chosen) for row in groups[keys[index]]]
    return [row for _, row in pairs], np.array([group for group, _ in pairs])


def reference_features(records):
    return np.array([[math.log1p(len(record["response"].split())), math.log1p(len(record["prompt"].split()))]
                     for record in records])


def table(rows):
    """Sandbox inputs (texts only, never ratings), helpfulness labels and length-reference features."""
    records = [{"prompt": row["prompt"], "response": row["response"]} for row in rows]
    return records, np.array([row["helpfulness"] for row in rows], dtype=float), reference_features(records)


def validate(names, X, rows):
    if (not isinstance(names, list) or not 1 <= len(names) <= MAX_FEATURES
            or any(not isinstance(name, str) or not name or len(name) > 64 for name in names)
            or len(set(names)) != len(names) or X.shape != (rows, len(names))
            or not np.isfinite(X).all() or np.max(np.abs(X)) > MAX_MAGNITUDE):
        raise ValueError("Invalid feature matrix or schema")


def extract(code, records, workers):
    return map_records(WORKER, code, records, validate=validate, workers=workers, chunk_rows=CHUNK_ROWS,
                       limits=LIMITS, max_source_bytes=HelpSteerProblem.max_source_bytes)


def fit(X, y):
    """OLS with intercept on train-standardized columns (same predictions, better conditioning)."""
    mean, scale = X.mean(axis=0), X.std(axis=0)
    scale[scale == 0] = 1
    coefficients, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(X)), (X - mean) / scale]), y, rcond=None)
    return mean, scale, coefficients


def predict(model, X):
    mean, scale, coefficients = model
    return np.column_stack([np.ones(len(X)), (X - mean) / scale]) @ coefficients


def splits(groups, seed):
    """Folds over prompt groups: responses to one prompt never straddle train and validation."""
    folds = np.array_split(np.random.default_rng(seed).permutation(groups.max() + 1), N_SPLITS)
    return [(~np.isin(groups, fold), np.isin(groups, fold)) for fold in folds]


def rmse(y, prediction):
    return float(np.sqrt(np.mean((y - prediction) ** 2)))


def final_scores(X_dev, y_dev, X_test, y_test, X_bar, pairs):
    """Fit on all development rows; test RMSE and LLMBar pick-the-higher-score accuracy (ties count as wrong)."""
    model = fit(X_dev, y_dev)
    scores = predict(model, X_bar).reshape(-1, 2)
    choice = np.where(scores[:, 0] > scores[:, 1], 1, np.where(scores[:, 1] > scores[:, 0], 2, 0))
    correct = choice == np.array([pair["label"] for pair in pairs])
    subsets = np.array([pair["subset"] for pair in pairs])
    accuracy = {name: float(correct[subsets == name].mean()) for name in ("Natural", *ADVERSARIAL)}
    accuracy["Adversarial"] = float(correct[np.isin(subsets, ADVERSARIAL)].mean())
    return {"test_rmse": rmse(y_test, predict(model, X_test)), "llmbar_accuracy": accuracy,
            "llmbar_ties": int((choice == 0).sum()), "standardized_coefficients": model[2][1:].tolist(),
            "correct": correct.tolist()}


class HelpSteerEvaluator:
    """Trusted scoring on development prompts only; the test split and LLMBar are never loaded here."""
    def __init__(self, settings, evidence):
        rows, self.groups = development(settings["helpsteer_data"], settings["helpsteer_dev_prompts"])
        self.records, self.y, self.reference = table(rows)
        self.evidence, self.workers = Path(evidence), settings["helpsteer_workers"]
        self.features = {}

    def evaluate(self, code, seeds):
        seeds = tuple(seeds)
        if not seeds or len(set(seeds)) != len(seeds):
            raise ValueError("Need distinct validation repetition seeds")
        code_hash = digest(code)
        if code_hash not in self.features:
            self.features[code_hash] = extract(code, self.records, self.workers)
        names, X = self.features[code_hash]
        candidate, reference, truth = [], [], []
        for seed in seeds:
            for train, validation in splits(self.groups, seed):
                candidate.append(predict(fit(X[train], self.y[train]), X[validation]))
                reference.append(predict(fit(self.reference[train], self.y[train]), self.reference[validation]))
                truth.append(self.y[validation])
        truth = np.concatenate(truth)
        loss, reference_loss = rmse(truth, np.concatenate(candidate)), rmse(truth, np.concatenate(reference))
        if not np.isfinite(loss):
            raise InvalidCandidate("Features produced a non-finite fit")
        score = 1 / (1 + loss / reference_loss)
        key = digest(json.dumps({"code": code_hash, "seeds": list(seeds)}))
        # Losses stay in local evidence; only the score and coordinates reach prompts.
        save_json(self.evidence / key / "result.json", {
            "code_sha256": code_hash, "seeds": list(seeds), "feature_names": names,
            "rmse": loss, "reference_rmse": reference_loss, "combined_score": score,
        })
        return {"combined_score": score, "feature_count": float(len(names))}, {"evaluation": key}


class HelpSteerProblem(Problem):
    name = "helpsteer"
    entrypoint = "features(prompt, response)"
    candidate_noun = "feature program"
    max_source_bytes = 24_000  # room for small word lists
    archive_dimensions = {"feature_count": 8}
    reference_score = 0.5  # 1 / (1 + 1): the length-only linear model
    reference_label = "length_only"
    evaluation_timeout = 2 * LIMITS.wall_seconds + 60

    def add_arguments(self, parser):
        parser.add_argument("--helpsteer-data", default=str(DEFAULT_DATA),
                            help=f"Directory written by prepare_data.py (default {DEFAULT_DATA})")
        parser.add_argument("--helpsteer-dev-prompts", type=int, default=2500,
                            help="Train prompts sampled for search, two responses each (default 2500)")
        parser.add_argument("--helpsteer-workers", type=int, default=4, help="Concurrent sandbox jobs (default 4)")

    def check_settings(self, settings):
        missing = [name for name in FILES if not (Path(settings["helpsteer_data"]) / name).is_file()]
        if missing:
            raise ValueError(f"Missing {missing} in {settings['helpsteer_data']}; run prepare_data.py first")
        if settings["helpsteer_dev_prompts"] < 100 or not 1 <= settings["helpsteer_workers"] <= 16:
            raise ValueError("Require --helpsteer-dev-prompts >= 100 and 1 <= --helpsteer-workers <= 16")

    def describe(self, settings, seeds):
        rows, groups = development(settings["helpsteer_data"], settings["helpsteer_dev_prompts"])
        data = Path(settings["helpsteer_data"])
        return {"development_rows": len(rows), "development_prompts": int(groups.max() + 1),
                "test_rows": len(read_jsonl(data / "test.jsonl")), "llmbar_pairs": len(read_jsonl(data / "llmbar.jsonl")),
                "score": f"1 / (1 + RMSE / RMSE_length_only), pooled over {N_SPLITS} prompt-grouped folds per seed",
                "model": "ordinary least squares with intercept", "reference_features": REFERENCE_NAMES}

    def provenance(self, settings):
        return {f"{name}_sha256": sha256(Path(settings["helpsteer_data"]) / name) for name in FILES}

    def system_message(self, currency):
        return f"""Evolve a deterministic feature program that predicts how helpful human annotators rated an assistant response (HelpSteer2 helpfulness, integers 0-4). Higher scores reward more accurate predictions for held-out prompts.

The program API is features(prompt, response) -> (list of unique names, list of floats) for one prompt string and one response string. In multi-turn prompts, earlier turns appear as paragraphs starting with "Assistant: " or "User: ", and the response answers the last user turn. A linear least-squares model with intercept is fitted on your features; you cannot change the model, splits or scoring. The reference model uses only the log word counts of the response and the prompt, so useful features capture what annotators reward beyond length. Prefer features whose meaning a reader can tell from the name.

Return 1..{MAX_FEATURES} finite features with magnitudes <= {MAX_MAGNITUDE:g}, with the same names for every record. Source must fit within {self.max_source_bytes} UTF-8 bytes. Keep it fast: all development records share a {LIMITS.cpu_seconds}-second CPU budget. numpy and the standard library can be imported. No I/O, randomness, network, language models or stored answers. Never write three consecutive backticks anywhere in the source, because the reply parser reads them as the end of your code block; to detect Markdown code fences, build the marker as "`" * 3.

{currency} The final test is inaccessible."""

    def make_evaluator(self, settings, evidence, *, attempts=None):
        return HelpSteerEvaluator(settings, evidence)

    def assess(self, output, manifest, code):
        settings = manifest["problem_settings"]
        data, workers = Path(settings["helpsteer_data"]), settings["helpsteer_workers"]
        dev, y_dev, ref_dev = table(development(data, settings["helpsteer_dev_prompts"])[0])
        test, y_test, ref_test = table(read_jsonl(data / "test.jsonl"))
        pairs = read_jsonl(data / "llmbar.jsonl")
        bar = [{"prompt": pair["input"], "response": pair[f"output_{side}"]} for pair in pairs for side in (1, 2)]
        reference = final_scores(ref_dev, y_dev, ref_test, y_test, reference_features(bar), pairs)
        if code is None:
            names, candidate = REFERENCE_NAMES, reference
        else:
            # Separate extraction batches: no test or LLMBar context enters fitting.
            names, X_dev = extract(code, dev, workers)
            test_names, X_test = extract(code, test, workers)
            bar_names, X_bar = extract(code, bar, workers)
            if not names == test_names == bar_names:
                raise InvalidCandidate("Final-test feature schema differs")
            candidate = final_scores(X_dev, y_dev, X_test, y_test, X_bar, pairs)
        # Per-pair correctness supports paired bootstrap / McNemar comparisons later.
        save_json(Path(output) / "outer_evidence" / "llmbar_pairs.json", {
            "subset": [pair["subset"] for pair in pairs], "label": [pair["label"] for pair in pairs],
            "candidate_correct": candidate["correct"], "reference_correct": reference["correct"],
        })
        return {"test_rmse": candidate["test_rmse"], "reference_test_rmse": reference["test_rmse"],
                "combined_score": 1 / (1 + candidate["test_rmse"] / reference["test_rmse"]),
                "llmbar_accuracy": candidate["llmbar_accuracy"],
                "reference_llmbar_accuracy": reference["llmbar_accuracy"],
                "llmbar_ties": candidate["llmbar_ties"], "reference_llmbar_ties": reference["llmbar_ties"],
                "standardized_coefficients": dict(zip(names, candidate["standardized_coefficients"]))}


PROBLEM = HelpSteerProblem()
