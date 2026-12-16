"""Smoke check through the real sandbox (needs bwrap and prepared data); no API calls.

PYTHONPATH=templates/problem .venv/bin/python -m helpsteer_problem.check
A candidate that recomputes the length reference must score exactly 0.5.
"""
import tempfile

from helpsteer_problem.problem import DEFAULT_DATA, PROBLEM, development, splits

REFERENCE = '''import math

def features(prompt, response):
    return (["log_response_words", "log_prompt_words"],
            [math.log1p(len(response.split())), math.log1p(len(prompt.split()))])
'''
RICHER = REFERENCE.replace('"log_prompt_words"]', '"log_prompt_words", "lines", "questions"]').replace(
    "math.log1p(len(prompt.split()))]",
    "math.log1p(len(prompt.split())), response.count(chr(10)), response.count('?')]")

settings = {"helpsteer_data": str(DEFAULT_DATA), "helpsteer_dev_prompts": 500, "helpsteer_workers": 4}
PROBLEM.check_settings(settings)
_, groups = development(settings["helpsteer_data"], settings["helpsteer_dev_prompts"])
for train, validation in splits(groups, 42):
    assert not set(groups[train]) & set(groups[validation]), "a prompt straddles train and validation"
with tempfile.TemporaryDirectory() as evidence:
    evaluator = PROBLEM.make_evaluator(settings, evidence)
    metrics, _ = evaluator.evaluate(REFERENCE, [42, 43])
    assert abs(metrics["combined_score"] - 0.5) < 1e-9, metrics
    print("reference-equivalent candidate:", metrics)
    print("length + lines + questions:", evaluator.evaluate(RICHER, [42, 43])[0])
print("helpsteer check passed")
