"""Summarize helpsteer runs per condition; stdlib only, no API or sandbox.

PYTHONPATH=templates/problem .venv/bin/python -m helpsteer_problem.analyze runs/hs-mem*-r* [--llmbar data/helpsteer/llmbar.jsonl]
Run names must look like hs-<condition>-r<repeat>. Test and LLMBar columns appear after --assess. Invalid rates need
the attempt records, which only the Great Lakes copy has (elsewhere they read None, not 0). --llmbar adds adversarial
accuracy split by surface cues of the wrong response.
Scores convert to percent RMSE reduction vs length-only: score = 1 / (1 + rmse / reference_rmse).
"""
import argparse
import itertools
import json
import math
import re
import statistics
from collections import Counter
from datetime import datetime
from pathlib import Path

LIST_LINE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s", re.M)


def reduction(score):
    return None if score is None else 100 * (2 - 1 / score)


def mcnemar(a, b):
    """Exact two-sided McNemar test on paired correctness: (a-only wins, b-only wins, p)."""
    wins = sum(x and not y for x, y in zip(a, b))
    losses = sum(y and not x for x, y in zip(a, b))
    n = wins + losses
    tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1))
    return wins, losses, min(1.0, 2 * tail / 2 ** n) if n else 1.0


def permutation_p(a, b):
    """Exact two-sided permutation p for a difference in means over all relabelings of the runs."""
    pooled, observed = a + b, abs(statistics.fmean(a) - statistics.fmean(b))
    hits = total = 0
    for chosen in itertools.combinations(range(len(pooled)), len(a)):
        x = [pooled[i] for i in chosen]
        y = [pooled[i] for i in range(len(pooled)) if i not in chosen]
        hits += abs(statistics.fmean(x) - statistics.fmean(y)) >= observed - 1e-12
        total += 1
    return hits / total


def load(path):
    return json.loads(path.read_text())


def content_words(text):
    return {word for word in re.findall(r"[a-z]+", text.lower()) if len(word) > 3}


# Surface cues of the wrong (dispreferred) LLMBar response relative to the right one.
CUES = {
    "wrong answer is longer": lambda prompt, right, wrong: len(wrong.split()) > len(right.split()),
    "wrong answer has more list lines": lambda prompt, right, wrong:
        len(LIST_LINE.findall(wrong)) > len(LIST_LINE.findall(right)),
    "wrong answer shares more prompt words": lambda prompt, right, wrong:
        len(content_words(wrong) & content_words(prompt)) > len(content_words(right) & content_words(prompt)),
}


def summarize(run):
    selection = load(run / "selection.json")
    diagnostics = selection["search_diagnostics"]
    calls = [load(path) for path in (run / "api_usage").glob("*.json")]
    usage = [call.get("usage") or {} for call in calls]
    prompt = sum(item.get("prompt_tokens") or 0 for item in usage)
    completion = sum(item.get("completion_tokens") or 0 for item in usage)
    cached = sum((item.get("prompt_tokens_details") or {}).get("cached_tokens") or 0 for item in usage)
    moments = [datetime.fromisoformat(row["recorded_at"]) for row in load(run / "progress.json")["rows"]]
    # In-loop evaluations are recorded with phase "proposal" (evaluation/callback.py).
    attempts = [outcome.parent for outcome in run.rglob("outcome.json") if outcome.parent.name.startswith("attempt-")
                and load(outcome.parent / "request.json")["phase"] == "proposal"]
    outcomes = Counter(load(attempt / "outcome.json")["status"] for attempt in attempts)
    stages = Counter(load(failure)["stage"] for attempt in attempts
                     if (failure := attempt / "failure" / "failure.json").exists())
    winner = next((row for row in selection["candidates"] if row["code_sha256"] == selection["code_sha256"]), {})
    row = {"run": run.name, "condition": re.fullmatch(r"hs-(.+)-r\d+", run.name).group(1),
           "selection": selection["kind"],
           "selected_features": winner.get("feature_count"),
           "final_selection_reduction_pct": reduction(selection["combined_score"]),
           "seed_final_reduction_pct": reduction((diagnostics["seed"]["final"] or {}).get("combined_score")),
           "best_in_loop_reduction_pct": reduction((diagnostics["progress"] or {}).get("best_score")),
           "proposals_to_best": (diagnostics["progress"] or {}).get("proposals_to_best"),
           "llm_calls": len(calls), "prompt_tokens": prompt, "completion_tokens": completion,
           "cached_prompt_share": cached / max(1, prompt),
           # Computational cost: provider-measured call time and the search's wall clock (first to last progress row).
           "llm_minutes": sum(call.get("elapsed_s") or 0 for call in calls) / 60,
           "search_minutes": (max(moments) - min(moments)).total_seconds() / 60,
           "invalid_rate": outcomes["invalid_candidate"] / sum(outcomes.values()) if attempts else None,
           "valid_per_million_tokens": 1e6 * outcomes["complete"] / (prompt + completion) if attempts else None,
           "invalid_stages": dict(stages)}
    if (run / "outer_assessment.json").exists():
        result = load(run / "outer_assessment.json")
        pairs = load(run / "outer_evidence" / "llmbar_pairs.json")
        adversarial = [subset != "Natural" for subset in pairs["subset"]]
        pick = lambda values: [value for value, keep in zip(values, adversarial) if keep]
        coefficients = sorted(result["standardized_coefficients"].items(), key=lambda item: -abs(item[1]))
        row.update({
            "test_rmse": result["test_rmse"], "reference_test_rmse": result["reference_test_rmse"],
            "test_reduction_pct": 100 * (1 - result["test_rmse"] / result["reference_test_rmse"]),
            **{f"llmbar_{name.lower()}": value for name, value in result["llmbar_accuracy"].items()},
            **{f"reference_llmbar_{name.lower()}": value for name, value in result["reference_llmbar_accuracy"].items()},
            "llmbar_mcnemar_all": mcnemar(pairs["candidate_correct"], pairs["reference_correct"]),
            "llmbar_mcnemar_adversarial": mcnemar(pick(pairs["candidate_correct"]), pick(pairs["reference_correct"])),
            "top_coefficients": coefficients[:6]})
    return row


def llmbar_failures(runs, data=None):
    """Pairs that every run gets wrong, per subset; with the LLMBar file, adversarial accuracy split by surface cue."""
    evidence = [load(run / "outer_evidence" / "llmbar_pairs.json") for run in runs]
    first = evidence[0]
    subsets = first["subset"]
    result = {"pairs": dict(Counter(subsets)),
              "wrong_in_every_run": dict(Counter(subset for i, subset in enumerate(subsets)
                                                 if not any(item["candidate_correct"][i] for item in evidence))),
              "length_only_wrong": dict(Counter(subset for i, subset in enumerate(subsets)
                                                if not first["reference_correct"][i]))}
    print(f"LLMBar pairs wrong in all {len(runs)} runs (length-only wrong): " + ", ".join(
        f"{subset} {result['wrong_in_every_run'].get(subset, 0)}/{n} ({result['length_only_wrong'].get(subset, 0)})"
        for subset, n in result["pairs"].items()))
    if data is not None:
        pairs = [json.loads(line) for line in data.read_text().splitlines()]
        if [pair["subset"] for pair in pairs] != subsets or [pair["label"] for pair in pairs] != first["label"]:
            raise ValueError(f"{data} is not the LLMBar file these runs were assessed on")
        flags = {name: [cue(pair["input"], pair[f"output_{pair['label']}"], pair[f"output_{3 - pair['label']}"])
                        for pair in pairs] for name, cue in CUES.items()}
        adversarial = [i for i, pair in enumerate(pairs) if pair["subset"] != "Natural"]

        def cell(index):
            return {"pairs": len(index),
                    "evolved": statistics.fmean(statistics.fmean(item["candidate_correct"][i] for i in index)
                                                for item in evidence),
                    "length_only": statistics.fmean(first["reference_correct"][i] for i in index)}

        result["cues"] = {f"{name}: {'yes' if value else 'no'}": cell([i for i in adversarial if flags[name][i] == value])
                          for name in CUES for value in (True, False)}
        # Formatting beyond length: the list-line split within each length relation.
        longer, lists = flags["wrong answer is longer"], flags["wrong answer has more list lines"]
        result["longer_by_list_lines"] = {
            f"longer {'yes' if a else 'no'}, more list lines {'yes' if b else 'no'}":
            cell([i for i in adversarial if longer[i] == a and lists[i] == b])
            for a in (True, False) for b in (True, False) if any(longer[i] == a and lists[i] == b for i in adversarial)}
        for name, value in {**result["cues"], **result["longer_by_list_lines"]}.items():
            print(f"  adversarial, {name:46} n={value['pairs']:3}  evolved {value['evolved']:.0%}  "
                  f"length-only {value['length_only']:.0%}")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--llmbar", type=Path, help="data/helpsteer/llmbar.jsonl, for errors by surface cue")
    args = parser.parse_args()
    rows = [summarize(path) for path in args.runs]
    numeric = list(dict.fromkeys(key for row in rows for key in row
                                 if isinstance(row[key], (int, float)) and not isinstance(row[key], bool)))
    conditions = sorted({row["condition"] for row in rows})
    table = {}
    for condition in conditions:
        group = [row for row in rows if row["condition"] == condition]
        table[condition] = {"runs": [row["run"] for row in group]}
        for key in numeric:
            values = [row[key] for row in group if row.get(key) is not None]
            if values:
                table[condition][key] = {"mean": statistics.fmean(values), "values": values,
                                         "sd": statistics.stdev(values) if len(values) > 1 else None, "n": len(values)}
    # With two conditions, an exact permutation test over runs; 3 vs 3 cannot go below p = 0.1.
    tests = {}
    if len(conditions) == 2:
        for key in numeric:
            first, second = (table[condition].get(key) for condition in conditions)
            if first and second and len(set(first["values"] + second["values"])) > 1:
                tests[key] = permutation_p(first["values"], second["values"])
    print(f"{'metric':32}" + "".join(f"{condition:>22}" for condition in conditions) + ("   perm_p" if tests else ""))
    for key in numeric:
        cells = []
        for condition in conditions:
            cell = table[condition].get(key)
            cells.append("-" if cell is None else
                         f"{cell['mean']:.4g}" + ("" if cell["sd"] is None else f" ± {cell['sd']:.2g}"))
        print(f"{key:32}" + "".join(f"{cell:>22}" for cell in cells) + (f"   {tests[key]:.3g}" if key in tests else ""))
    for row in rows:
        extra = f" | invalid stages: {row['invalid_stages']}" if row["invalid_stages"] else ""
        if "llmbar_mcnemar_adversarial" in row:
            wins, losses, p = row["llmbar_mcnemar_adversarial"]
            extra += f" | adversarial vs length: +{wins}/-{losses} p={p:.3g} | top: " + ", ".join(
                f"{name} {value:+.2f}" for name, value in row["top_coefficients"][:3])
        print(f"{row['run']}: {row['selection']}, {row['selected_features']} features{extra}")
    assessed = [path for path, row in zip(args.runs, rows) if "test_rmse" in row]
    failures = llmbar_failures(assessed, args.llmbar) if assessed else None
    output = args.runs[0].parent / "helpsteer_summary.json"
    output.write_text(json.dumps({"runs": rows, "conditions": table, "permutation_p": tests,
                                  "llmbar_failures": failures}, indent=2))
    print(f"Saved {output}")


if __name__ == "__main__":
    assert reduction(0.5) == 0 and abs(reduction(1 / 1.9) - 10) < 1e-9
    assert mcnemar([1, 1, 0], [0, 1, 1]) == (1, 1, 1.0) and mcnemar([1] * 10, [0] * 10)[2] < 0.01
    assert permutation_p([1, 2, 3], [4, 5, 6]) == 0.1 and permutation_p([1, 2, 3, 4], [1, 2, 3, 4]) == 1.0
    assert len(LIST_LINE.findall("- a\n2. b\nc")) == 2 and CUES["wrong answer is longer"]("", "a", "a b")
    main()
