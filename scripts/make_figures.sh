#!/usr/bin/env bash
# Rebuild the paper's results from saved runs (no training). Figures go to figures/output/,
# Brock--Hommes tables to outputs/bh-analysis/.
# Needs the outputs of scripts/run_bh.sh and scripts/run_fw.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"

# Brock--Hommes: Table 1, Table B2, Fig. 5 (boxplots), Fig. 4 (posterior panels), Fig. A1.
"$PY" bh_analysis.py
"$PY" bh_posterior_panels.py
"$PY" figures/bh_scratch_figure.py

# Franke--Westerhoff: Figs. 6 and 7 (posterior panels), Figs. 8 and B2 (SBC histograms).
"$PY" figures/fw/plot_fw_posteriors.py
"$PY" figures/fw/resample_sbc_ranks.py
"$PY" figures/fw/plot_sbc_histograms.py
