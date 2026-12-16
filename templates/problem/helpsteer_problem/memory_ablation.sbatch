#!/bin/bash
# Memory ablation: inherited design notes off (0) vs harness default (0.5), 3 repeats each,
# all from the same shared start. Submit from the repo root:  sbatch templates/problem/helpsteer_problem/memory_ablation.sbatch
#SBATCH --job-name=hs-memory
#SBATCH --account=cse595f26_class
#SBATCH --partition=standard
#SBATCH --array=0-5
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=runs/slurm-%A_%a.out
set -euo pipefail
export PATH=$HOME/.local/bin:$PATH
export OPENAI_API_KEY=$(cat ~/.openai_key)

START=${START:-runs/hs-pilot2/initialization}
EPOCHS=${EPOCHS:-6}
PER_EPOCH=${PER_EPOCH:-10}
PROBABILITY=(0 0.5)
NAME=(mem0 mem05)
condition=$((SLURM_ARRAY_TASK_ID % 2))
repeat=$((SLURM_ARRAY_TASK_ID / 2 + 1))

PYTHONPATH=templates/problem .venv/bin/python -m evolve_harness \
  --problem helpsteer_problem.problem:PROBLEM \
  --output "runs/hs-${NAME[$condition]}-r$repeat" \
  --llm-config templates/problem/helpsteer_problem/luna_openai_low.yaml \
  --initial-from "$START" \
  --rationale-inclusion-probability "${PROBABILITY[$condition]}" \
  --epochs "$EPOCHS" --iterations-per-epoch "$PER_EPOCH" --run
