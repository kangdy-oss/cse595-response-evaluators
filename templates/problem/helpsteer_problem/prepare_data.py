"""Download HelpSteer2 and LLMBar into JSONL files for helpsteer_problem (standard library only).

Run once from the repository root:
.venv/bin/python templates/problem/helpsteer_problem/prepare_data.py

Writes train.jsonl (search data), test.jsonl (the official HelpSteer2 validation split,
used only by --assess) and llmbar.jsonl (419 instruction-following pairs, also --assess only).
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import urllib.request
from pathlib import Path

DEFAULT_OUTPUT = Path(__file__).resolve().parents[3] / "data" / "helpsteer"
HELPSTEER = "https://huggingface.co/datasets/nvidia/HelpSteer2/resolve/main/{}.jsonl.gz"
LLMBAR = "https://raw.githubusercontent.com/princeton-nlp/LLMBar/main/Dataset/LLMBar/{}/dataset.json"
LLMBAR_SUBSETS = {"Natural": "Natural", "Neighbor": "Adversarial/Neighbor", "GPTInst": "Adversarial/GPTInst",
                  "GPTOut": "Adversarial/GPTOut", "Manual": "Adversarial/Manual"}
ATTRIBUTES = ("helpfulness", "correctness", "coherence", "complexity", "verbosity")
TURN = re.compile(r"\n?<extra_id_1>(User|Assistant)\n")


def fetch(url):
    with urllib.request.urlopen(url, timeout=300) as response:
        return response.read()


def readable(prompt):
    """Multi-turn prompts: earlier turns become 'Assistant: '/'User: ' paragraphs; the response answers the last user turn."""
    return TURN.sub(lambda match: f"\n\n{match.group(1)}: ", prompt)


def helpsteer(split):
    rows = []
    for line in gzip.decompress(fetch(HELPSTEER.format(split))).decode().splitlines():
        row = json.loads(line)
        if not all(row[name] in range(5) for name in ATTRIBUTES):
            raise ValueError(f"Unexpected rating in {split}: {row}")
        rows.append({"prompt": readable(row["prompt"]), "response": row["response"],
                     **{name: row[name] for name in ATTRIBUTES}})
    return rows


def llmbar():
    rows = []
    for subset, path in LLMBAR_SUBSETS.items():
        for pair in json.loads(fetch(LLMBAR.format(path))):
            if pair["label"] not in (1, 2):
                raise ValueError(f"Unexpected LLMBar label: {pair}")
            rows.append({"subset": subset, **{key: pair[key] for key in ("input", "output_1", "output_2", "label")}})
    return rows


def write_jsonl(path, rows):
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help=f"Output directory (default {DEFAULT_OUTPUT})")
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", helpsteer("train")), ("test", helpsteer("validation")), ("llmbar", llmbar())):
        write_jsonl(output / f"{name}.jsonl", rows)
        print(f"{name}: {len(rows)} rows -> {output / f'{name}.jsonl'}")


if __name__ == "__main__":
    main()
