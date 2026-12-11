# SNPE-TTT: Adapting Neural Posterior Estimators for Simulation-Based Inference in Agent-Based Models

Code, reference posteriors and result tables for the paper

> Junyao Zhang, Jinglai Li and Junqi Tang. *Adapting Neural Posterior Estimators for Simulation-Based Inference in Agent-Based Models.* Submitted to *Computational Statistics*.

SNPE test-time training (SNPE-TTT) takes a conditional normalizing flow trained by sequential neural posterior estimation (SNPE) on a source task and adapts it to a related target task with a small simulation budget (four rounds, 2,500 simulations). Four update strategies share the same simulation and training schedule:

| Paper name | Code name | What is updated |
|---|---|---|
| SNPE-FPA | `fullft` | all network parameters |
| SNPE-LoRA | `lora` | low-rank adapters (rank 8) on the frozen network |
| GradSubspace-FPA | `gradspace_ttt_v2` | weights restricted to subspaces from target-task gradients, basis refreshed each round |
| GradSubspace-PEA | `gradspace_pea_v2` | coordinates in a fixed gradient subspace estimated once |

Experiments:

* **Brock–Hommes (Section 4)**, tractable likelihood: source β = 120 → target β = 60, evaluated against a Metropolis–Hastings reference posterior with Wasserstein distance and MMD² over 20 repeated fits.
* **Franke–Westerhoff (Section 5)**, intractable likelihood: source β = 0.8 → target β = 1, evaluated by simulation-based calibration over 100 target observations.

## Repository layout

```
.
├── gradspace_v2.py                  # GradSubspace-FPA / -PEA parametrisations
├── fullft_lora_multiseed_runner.py  # BH: SNPE-FPA and SNPE-LoRA, repeated over seeds
├── gradspace_v2_runner.py           # BH: GradSubspace-FPA and -PEA, repeated over seeds
├── single_seed_baselines.py         # BH: unadapted source estimator and SNPE from scratch
├── bh_analysis.py                   # BH: WASS / MMD², summaries, paired tests, boxplots
├── analysis_common.py               # shared summaries, Wilcoxon–Holm tests, boxplot drawing
├── gradspace_v2_analysis.py         # posterior discrepancy metrics (WASS, MMD²)
├── bh_posterior_panels.py           # BH posterior panels
├── lf_experiments/                  # FW: simulator wrapper, training, sampling, SBC, analysis
├── reference/                       # BH MH reference posteriors and the script that makes them
├── figures/                         # plotting scripts (FW figures in figures/fw/)
├── scripts/                         # run_bh.sh, run_fw.sh, make_figures.sh
├── results/                         # the result tables behind the paper (CSV / JSON)
└── sbi4abm1/                        # vendored, modified copy of sbi4abm (Dyer et al., 2024)
```

`sbi4abm1/` is a modified copy of [sbi4abm](https://github.com/joelnmdyer/sbi4abm) (which itself bundles a version of [sbi](https://github.com/sbi-dev/sbi)). The scripts load it under the import name `sbi4abm`, so nothing needs to be installed from it. It contains the Brock–Hommes and Franke–Westerhoff simulators, the observations used in the paper (`sbi4abm1/data/BH_Beta60`, `BH_Beta120`) and the pre-trained β = 120 source estimator (`sbi4abm1/utils/Beta120SNPE/`).

## Installation

The experiments were run with Python 3.12.7, PyTorch 2.5.1 and NumPy 1.26.4 on CPU (macOS, Apple silicon).

```bash
git clone <this repository>
cd SNPE-TTT
python -m venv .venv && source .venv/bin/activate   # or a conda environment with Python 3.12
pip install -r requirements.txt
```

All commands below are run from the repository root. Outputs go to `outputs/` (git-ignored); figures go to `figures/output/`.

## Reproducing the paper

### Brock–Hommes (Section 4, Appendices A.2 and B)

```bash
bash scripts/run_bh.sh
```

This runs (resumably) the 20 repeated adaptations per strategy, one 10,000-draw fit per strategy for the posterior panels, and the two single-seed controls. Each fit takes about 5–8 minutes on one laptop CPU, about 9 hours in total.

The reference posteriors are included. To regenerate them:

```bash
python reference/bh_mh_reference.py --task target   # beta = 60, reference/gt_beta60_posterior.txt
python reference/bh_mh_reference.py --task source   # beta = 120, reference/gt_beta120_posterior.txt
```

Both commands reproduce the included files exactly. The target recipe is the one stated in Appendix C.2: one random-walk chain from (0.9, 0.2, 0.9, −0.2), proposal covariance equal to the source-posterior covariance plus 10⁻⁶I scaled by 2/√4, 100,000 iterations, 5,000 discarded and thinning by ten (9,500 draws).

### Franke–Westerhoff (Section 5, Appendix B.2)

```bash
bash scripts/run_fw.sh
```

This trains the β = 0.8 source estimator (10 rounds × 1,000 simulations) and runs the formal stage (100 target observations at β = 1), the no-shift controls and the extra-seed repeats, then writes the summary tables. It is resumable and takes roughly two to three days on one CPU core. Use `bash lf_experiments/run.sh --models fw --stage paper --dry-run` to see the plan first. (`lf_experiments` also contains a Hopfield model that is not part of the paper.)

### Figures and tables

After both runs:

```bash
bash scripts/make_figures.sh
```

| Paper item | Command | Output |
|---|---|---|
| Table 1, Fig. 5, Table B2 | `python bh_analysis.py` | `outputs/bh-analysis/` (`bh_v2_multiseed_summary.csv`, `bh_v2_paired_tests.csv`, `bh_v2_*_boxplot.pdf`) |
| Fig. 4 | `python bh_posterior_panels.py` | `figures/output/bh_*_posterior.jpg` |
| Fig. A1, scratch WASS / MMD² | `python single_seed_baselines.py --tasks bh` then `python figures/bh_scratch_figure.py` | `outputs/single-seed-baselines/bh/…/metrics.json`, `figures/output/bh_scratch_detail.pdf` |
| Figs. 6 and 7 | `python figures/fw/plot_fw_posteriors.py` | `figures/output/fw_*_posterior.pdf` |
| Figs. 8 and B2 | `python figures/fw/resample_sbc_ranks.py` then `python figures/fw/plot_sbc_histograms.py` | `figures/output/fw_sbc_*.pdf` |
| Table B1 | `python -m lf_experiments.analyze outputs/fw-paper-target-v2` | `outputs/fw-paper-target-v2/summary.csv` |

Fig. 3 shows MH reference posteriors for the Brock–Hommes source and target tasks; the files used for every evaluation are in `reference/`.

## Results included

`results/` holds the numbers reported in the paper, so they can be checked without rerunning anything:

* `results/bh/bh_multiseed_metrics.csv`: WASS and MMD² for every seed and strategy (20 × 4); `bh_multiseed_summary.csv` (Table 1); `bh_paired_tests.csv` (Table B2); `bh_single_seed_controls.csv` (scratch and unadapted source estimator, Appendix A.2).
* `results/fw/`: per-observation scores, coverage summaries (Table B1), the SBC ranks behind Figs. 8 and B2 (`sbc_resampled_ranks.csv`, `sbc_resampled_summary.json`) and the run configuration.

All data are simulated; no external data are used.

## Citation

```bibtex
@article{zhang_snpe_ttt,
  title  = {Adapting Neural Posterior Estimators for Simulation-Based Inference in Agent-Based Models},
  author = {Zhang, Junyao and Li, Jinglai and Tang, Junqi},
  note   = {Submitted to Computational Statistics}
}
```

The simulators and the SNPE implementation come from sbi4abm:

```bibtex
@article{dyer2024black,
  title   = {Black-box {B}ayesian inference for agent-based models},
  author  = {Dyer, Joel and Cannon, Patrick and Farmer, J. Doyne and Schmon, Sebastian M.},
  journal = {Journal of Economic Dynamics and Control},
  volume  = {161},
  pages   = {104827},
  year    = {2024}
}
```

## Licence

This repository includes a modified copy of sbi4abm and of sbi, both released under the GNU Affero General Public License v3.0, so the repository as a whole is distributed under the same licence (see `LICENSE`).
