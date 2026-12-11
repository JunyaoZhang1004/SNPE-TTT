"""Metropolis--Hastings reference posteriors for the Brock--Hommes model (Appendix C.2).

The likelihood is exact: each observation is Gaussian given the three previous values
(Equation 25 of the paper), with R = 1.01 and sigma = 0.04.

Two recipes are provided, one for each reference file in this folder:

* ``target`` (beta = 60, ``gt_beta60_posterior.txt``): the recipe stated in Appendix C.2.
  One random-walk chain starts at (0.9, 0.2, 0.9, -0.2); the Gaussian proposal covariance is the
  covariance of the source SNPE posterior samples plus 1e-6 I, scaled by 2/sqrt(4); 100,000
  iterations, 5,000 discarded, thinning by ten, 9,500 retained draws (seed 123).
* ``source`` (beta = 120, ``gt_beta120_posterior.txt``): an isotropic random walk with standard
  deviation 0.05 from (0.5, 0.5, 0.5, -0.5); 5,000 burn-in and 30,000 retained draws (seed 123).

Both recipes reproduce the files in this folder exactly.

    python reference/bh_mh_reference.py --task target
    python reference/bh_mh_reference.py --task source
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "sbi4abm1" / "data"
R = 1.01
SIGMA = 0.04
THETA_STAR = np.array([0.9, 0.2, 0.9, -0.2])


def log_likelihood(theta: np.ndarray, y: np.ndarray, beta: float) -> float:
    g2, b2, g3, b3 = theta
    g = np.array([0.0, g2, g3, 1.01])
    b = np.array([0.0, b2, b3, 0.0])
    scale = SIGMA / R
    x0 = x1 = x2 = 0.0
    ll = 0.0
    for t in range(len(y)):
        rx1 = R * x1
        exponents = beta * (x2 - rx1) * (g * x0 + b - rx1)
        exponents -= exponents.max()
        n = np.exp(exponents)
        n /= n.sum()
        mean = (n * (g * x2 + b)).sum() / R
        ll -= 0.5 * ((y[t] - mean) / scale) ** 2
        x0, x1, x2 = x1, x2, y[t]
    return ll - len(y) * np.log(scale * np.sqrt(2.0 * np.pi))


def log_posterior(theta: np.ndarray, y: np.ndarray, beta: float) -> float:
    g2, b2, g3, b3 = theta
    if not (0 <= g2 <= 1 and 0 <= b2 <= 1 and 0 <= g3 <= 1 and -1 <= b3 <= 0):
        return -np.inf
    return log_likelihood(theta, y, beta)


def mh_appendix(y, beta, source_samples, n_samples=100_000, burn_in=5_000, thin=10, seed=123):
    """Recipe of Appendix C.2 (pre-drawn Gaussian increments, symmetric proposal)."""
    d = 4
    cov = (np.cov(source_samples.T) + 1e-6 * np.eye(d)) * (2 / np.sqrt(d))
    np.random.seed(seed)
    steps = stats.multivariate_normal.rvs(np.zeros(d), cov, size=n_samples)
    uniforms = np.random.random(n_samples)
    chain = np.empty((n_samples, d))
    theta = THETA_STAR.copy()
    lp = log_posterior(theta, y, beta)
    accepted = 0
    for t in range(n_samples):
        proposal = theta + steps[t]
        lp_new = log_posterior(proposal, y, beta)
        if lp_new != -np.inf and np.log(uniforms[t]) < min(0.0, lp_new - lp):
            theta, lp = proposal, lp_new
            accepted += 1
        chain[t] = theta
    return chain[burn_in::thin], accepted / n_samples


def mh_isotropic(y, beta, n_keep=30_000, burn_in=5_000, step=0.05, seed=123):
    rng = np.random.default_rng(seed)
    theta = np.array([0.5, 0.5, 0.5, -0.5])
    lp = log_posterior(theta, y, beta)
    chain = np.zeros((burn_in + n_keep, 4))
    accepted = 0
    for t in range(burn_in + n_keep):
        proposal = theta + rng.normal(0, step, size=4)
        lp_new = log_posterior(proposal, y, beta)
        if np.log(rng.uniform()) < lp_new - lp:
            theta, lp = proposal, lp_new
            accepted += 1
        chain[t] = theta
    return chain[burn_in:], accepted / (burn_in + n_keep)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=["target", "source"], default="target")
    parser.add_argument("--out", type=Path, help="output file (default: reference/<file> of this repository)")
    args = parser.parse_args(argv)
    if args.task == "target":
        y = np.loadtxt(DATA / "BH_Beta60" / "obs.txt").reshape(-1)
        source = np.loadtxt(ROOT / "sbi4abm1" / "utils" / "Beta120SNPE" / "samples.txt")
        samples, acc = mh_appendix(y, 60.0, source)
        out = args.out or ROOT / "reference" / "gt_beta60_posterior.txt"
    else:
        y = np.loadtxt(DATA / "BH_Beta120" / "obs.txt").reshape(-1)
        samples, acc = mh_isotropic(y, 120.0)
        out = args.out or ROOT / "reference" / "gt_beta120_posterior.txt"
    np.savetxt(out, samples)
    print(f"{args.task}: acceptance {acc:.3f}, kept {samples.shape}, mean {np.round(samples.mean(0), 4)} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
