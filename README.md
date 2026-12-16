# Interpretable response evaluators

Code and run records for case study 4, "Interpretable Response Evaluators", of our CSE 595 (Fall 2026) final project on OpenEvolve.

OpenEvolve writes a Python function `features(prompt, response)` that returns up to 32 named features. A fixed linear regression on the standardized features predicts the 0–4 helpfulness rating from HelpSteer2, so every weight can be read. We compare this evaluator with a length-only baseline (the log word counts of the response and the prompt). We also test whether showing the LLM the design notes of earlier programs (memory) finds better programs for the same number of tokens, and whether the evolved evaluators pick the response that follows the instruction on LLMBar.

## Results

12 runs: 6 with memory off and 6 with memory on. Each run makes 60 proposals with `gpt-6-luna`, and all runs start from the same program.

| Mean of six runs | Memory off | Memory on | p |
|---|---|---|---|
| Test RMSE (length-only: 1.239) | 1.217 | 1.216 | 0.65 |
| RMSE reduction at the full token budget (%) | 1.60 | 1.61 | 0.89 |
| LLMBar adversarial accuracy, pooled (%) | 39.3 | 36.7 | 0.08 |
| Invalid proposals (%) | 14.3 | 6.1 | 0.024 |
| Tokens per proposal (thousands) | 14.0 | 15.4 | 0.31 |
| Valid programs per million tokens | 61.8 | 61.6 | 0.98 |

p is from an exact permutation test over all 924 ways to split the 12 runs, before the Holm correction. No difference is significant after it.

- Every final evaluator beat the length-only baseline on the HelpSteer2 test set: RMSE fell 1.8% on average.
- Memory gave no gain per token. Fewer proposals were invalid, but each proposal used more tokens. The drop in invalid proposals also came only from runs 1–3.
- On LLMBar's adversarial pairs, accuracy rose from 21.5% (length-only) to 40.1% (mean of the four subsets). This is still below the 50% expected from guessing.

## What is in this repository

| Path | Contents |
|---|---|
| `templates/problem/helpsteer_problem/` | The case study: data download (`prepare_data.py`), problem definition and scorer (`problem.py`), sandbox worker (`worker.py`), smoke check (`check.py`), LLM settings (`luna_openai_low.yaml`), the SLURM script for the runs (`memory_ablation.sbatch`) and the analysis scripts (`analyze.py`, `token_budget.py`, `length_control.py`) |
| `evolve_harness/` | The search harness our team built on OpenEvolve, written by Yilin (Tony) Zhuang. Its manual is `HARNESS.md`. |
| `openevolve/` | OpenEvolve (upstream, Apache-2.0) |
| `runs/` | Records of the 12 runs (`hs-mem0-r*`: memory off, `hs-mem05-r*`: memory on), the shared start program (`hs-pilot2/initialization/`), and the summary files the report's numbers come from (`helpsteer_summary.json`, `token_budget.json`, `length_control.json`) |
| `results/` | Token-budget figures. `response_evaluators_token_budget_col.png` is the one in the report. |

Each run folder holds:
- the final evaluator (`selected_policy.py`) and the frozen settings (`manifest.json`);
- the start it reused (`initialization/`);
- every evaluation attempt, with the candidate's source and any failure (`evaluation_attempts/`);
- the search progress and final selection (`progress.json`, `selection.json`, `evidence/`);
- the one-time test and LLMBar results (`outer_assessment.json`, `outer_evidence/`);
- the token counts of every LLM call (`api_usage/`).

Two parts stay on the Great Lakes cluster because of their size: the search transcripts (`epoch_*/`, about 215 MB for the 12 runs) and the resume checkpoints (about 120 MB). File paths inside the records point to the original copy on the cluster.

## Check the numbers from the run records

This needs only Python 3.10+ and the standard library: no API key, sandbox or data.

```bash
export PYTHONPATH=templates/problem
python3 -m helpsteer_problem.analyze runs/hs-mem*-r*        # results table, LLMBar, top weights
python3 -m helpsteer_problem.token_budget runs/hs-mem*-r*   # token-budget comparison; --plot fig.png needs matplotlib
```

Both scripts write their summary next to the run folders (`runs/helpsteer_summary.json`, `runs/token_budget.json`), and `git checkout runs/` restores the committed files. The LLMBar failure analysis by surface cue also needs the LLMBar data: run `prepare_data.py` first, then add `--llmbar data/helpsteer/llmbar.jsonl` to `analyze`.

## Run the experiment

This needs Linux with bubblewrap (`bwrap`). Candidate programs run only inside the sandbox, and the harness refuses to run without it. The API key comes only from the environment (`OPENAI_API_KEY`), never from files in this repository.

```bash
python3 -m venv .venv && .venv/bin/pip install -e .
.venv/bin/python templates/problem/helpsteer_problem/prepare_data.py       # writes data/helpsteer/ (not committed)
PYTHONPATH=templates/problem .venv/bin/python -m helpsteer_problem.check  # sandbox smoke check, no API calls
```

The 12 runs were SLURM array jobs on Great Lakes, submitted from the repository root:
- runs 1–3: array tasks 0–5, with `sbatch templates/problem/helpsteer_problem/memory_ablation.sbatch`;
- runs 4–6: tasks 6–11, with `sbatch --array=6-11 templates/problem/helpsteer_problem/memory_ablation.sbatch`.

Each task is one run. The script uses our course's SLURM account, so change it for your cluster. Every run starts from the shared start program in `runs/hs-pilot2/initialization` (`--initial-from`). Without that option, the harness has the LLM write new start programs. To run once without SLURM:

```bash
export OPENAI_API_KEY=...   # your key
PYTHONPATH=templates/problem .venv/bin/python -m evolve_harness \
  --problem helpsteer_problem.problem:PROBLEM --output runs/hs-test \
  --llm-config templates/problem/helpsteer_problem/luna_openai_low.yaml \
  --initial-from runs/hs-pilot2/initialization \
  --rationale-inclusion-probability 0.5 --epochs 6 --iterations-per-epoch 10 --run
```

After a run, repeat the command with `--assess` instead of `--run` to score the selected program once on the HelpSteer2 test split and LLMBar. A second assessment is refused. `length_control.py` also needs the sandbox and the data.

## Data

The data is not included. `prepare_data.py` downloads it from these sources:

- HelpSteer2 (NVIDIA, CC-BY-4.0): https://huggingface.co/datasets/nvidia/HelpSteer2
- LLMBar (Princeton NLP): https://github.com/princeton-nlp/LLMBar

## License

Apache License 2.0 (see `LICENSE`), the license of OpenEvolve and of our team's repository.
