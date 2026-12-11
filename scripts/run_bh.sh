#!/usr/bin/env bash
# Brock--Hommes experiment (Section 4): beta = 120 source estimator adapted to beta = 60.
# Run from the repository root:  bash scripts/run_bh.sh
# Runs are resumable: finished seeds and methods are reused on a rerun.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
export PYTHONUNBUFFERED=1

# 1. Twenty repeated adaptations per method (Table 1, Fig. 5, Table B2): 5,000 draws each.
"$PY" fullft_lora_multiseed_runner.py --methods fullft lora \
  --source-task bh_beta120 --target-task bh_beta60 --n-sims 500 500 500 1000 \
  --posterior-samples 5000 --lora-rank 8 --lora-alpha 8
"$PY" gradspace_v2_runner.py --methods gradspace_ttt_v2 gradspace_pea_v2 \
  --source-task bh_beta120 --target-task bh_beta60 --n-sims 500 500 500 1000 \
  --rank 8 --basis-batches 4 --posterior-samples 5000

# 2. One fit per method with 10,000 draws for the posterior panels (Fig. 4).
"$PY" fullft_lora_multiseed_runner.py --methods fullft lora --seeds 123 \
  --output-root outputs/posterior-10000/fullft_lora_bh \
  --source-task bh_beta120 --target-task bh_beta60 --n-sims 500 500 500 1000 \
  --posterior-samples 10000 --lora-rank 8 --lora-alpha 8
"$PY" gradspace_v2_runner.py --methods gradspace_ttt_v2 gradspace_pea_v2 --seeds 123 \
  --output-root outputs/posterior-10000/gradspace_v2_bh \
  --source-task bh_beta120 --target-task bh_beta60 --n-sims 500 500 500 1000 \
  --rank 8 --basis-batches 4 --posterior-samples 10000

# 3. Single-seed controls: unadapted source estimator and SNPE from scratch (Appendix A.2).
"$PY" single_seed_baselines.py --tasks bh --seed 123
