#!/usr/bin/env bash
# Franke--Westerhoff experiment (Section 5): source beta = 0.8, target beta = 1.
# Run from the repository root:  bash scripts/run_fw.sh
# Trains the source estimator (10 rounds x 1,000 simulations) and then runs the formal stage
# (100 target observations), the no-shift controls and the extra-seed repeats. Resumable.
set -euo pipefail
cd "$(dirname "$0")/.."
export LF_PYTHON="${PYTHON:-python}"

# Optional: inspect the plan and budget without training.
# bash lf_experiments/run.sh --models fw --stage paper --output-root outputs/fw-paper-target-v2 --dry-run

bash lf_experiments/run.sh --models fw --stage paper --output-root outputs/fw-paper-target-v2

# Coverage and interval-width summaries (Table B1), per-observation scores and SBC rank bins.
"$LF_PYTHON" -m lf_experiments.analyze outputs/fw-paper-target-v2
