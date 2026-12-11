"""Sample the learned density restricted to the unit-cube prior.

MCMC is a diagnosed fallback, not a guarantee of posterior accuracy or iid draws.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import time
import warnings

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class SamplingConfig:
    method: str = 'auto'
    rejection_max_draws: int = 2000000
    probe_draws: int = 16384
    batch_size: int = 4096
    mcmc_chains: int = 4
    mcmc_draws_per_chain: int = 2000
    mcmc_warmup: int = 500
    mcmc_thin: int = 1
    rhat_max: float = 1.01
    ess_min: int = 400

    def __post_init__(self):
        if self.method not in ('auto', 'rejection', 'mcmc'):
            raise ValueError('sampling method must be auto, rejection or mcmc')
        if min(self.rejection_max_draws, self.probe_draws, self.batch_size,
               self.mcmc_draws_per_chain, self.mcmc_thin, self.ess_min) <= 0:
            raise ValueError('sampling budgets must be positive')
        if self.mcmc_chains < 2 or self.mcmc_warmup < 0 or self.rhat_max <= 1:
            raise ValueError('MCMC requires multiple chains, nonnegative warmup and R-hat limit >1')


class SamplingFailure(RuntimeError):
    def __init__(self, message, diagnostics):
        super().__init__(message)
        self.diagnostics = diagnostics


def chain_diagnostics(chains, cfg):
    """Check all three parameters and their three pairwise SBC projections."""
    import arviz as az
    chains = np.asarray(chains, dtype=float)
    if chains.ndim != 3 or chains.shape[-1] != 3:
        raise ValueError('Expected chains x draws x 3')
    if (not np.isfinite(chains).all() or ((chains < 0) | (chains > 1)).any()
            or chains.shape[0] < 2 or chains.shape[1] < 4):
        return {'reliable': False, 'reason': 'invalid or insufficient chain draws'}
    projections = np.concatenate([chains] + [
        ((chains[..., i]+chains[..., j])/np.sqrt(2))[..., None]
        for i, j in ((0, 1), (0, 2), (1, 2))], axis=-1)
    values = {'rhat': [], 'ess_bulk': [], 'ess_tail': []}
    with warnings.catch_warnings(), np.errstate(invalid='ignore', divide='ignore'):
        warnings.simplefilter('ignore', RuntimeWarning)
        for i in range(6):
            x = projections[..., i]
            values['rhat'].append(float(az.rhat(x, method='rank')))
            values['ess_bulk'].append(float(az.ess(x, method='bulk')))
            values['ess_tail'].append(float(az.ess(x, method='tail')))
    reliable = (all(np.isfinite(v) for group in values.values() for v in group)
                and max(values['rhat']) <= cfg.rhat_max
                and min(values['ess_bulk']+values['ess_tail']) >= cfg.ess_min)
    # JSON must not contain NaN/Inf, including diagnostic failures.
    return {**{k: [v if np.isfinite(v) else None for v in group]
               for k, group in values.items()},
            'reliable': bool(reliable), 'rhat_limit': cfg.rhat_max,
            'ess_minimum': cfg.ess_min, 'chains': chains.shape[0],
            'diagnostic_draws_per_chain': chains.shape[1]}


class _FixedEmbedding(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.register_buffer('value', value.detach())

    def forward(self, x):
        return self.value.expand(x.shape[0], *self.value.shape[1:])


def _fixed_context_net(net, y):
    if not hasattr(net, '_embedding_net'):
        return net
    # Copy only the module map: weights and flow transforms remain read-only.
    cached = copy.copy(net)
    cached._modules = net._modules.copy()
    cached._embedding_net = _FixedEmbedding(net._embedding_net(y))
    return cached


def _draw_mcmc(net, y, n, cfg):
    from sbi4abm.sbi.inference.posteriors.direct_posterior import DirectPosterior
    from sbi4abm.sbi.utils import BoxUniform
    device = y.device
    prior = BoxUniform(torch.zeros(3, device=device), torch.ones(3, device=device))
    cached = _fixed_context_net(net, y)
    posterior = DirectPosterior('snpe', cached, prior, x_shape=y.shape,
                                device=str(device))
    per_chain = max(cfg.mcmc_draws_per_chain, (n+cfg.mcmc_chains-1)//cfg.mcmc_chains)
    count = per_chain*cfg.mcmc_chains
    try:
        draws = posterior.sample((count,), x=y, show_progress_bars=False,
            sample_with='mcmc', mcmc_method='slice_np_vectorized',
            mcmc_parameters={'num_chains': cfg.mcmc_chains, 'thin': cfg.mcmc_thin,
                             'warmup_steps': cfg.mcmc_warmup, 'init_strategy': 'prior',
                             'enable_transform': True})
    finally:
        # Legacy sample() ends with train(True); the shallow copy shares flow
        # children, so restore their mode even when the backend raises.
        net.eval()
    # The legacy vectorized sampler flattens chains in chain-major order.
    chains = draws.detach().cpu().numpy().reshape(cfg.mcmc_chains, per_chain, 3)
    diagnostics = chain_diagnostics(chains, cfg)
    if not diagnostics['reliable']:
        raise SamplingFailure('MCMC convergence/ESS diagnostics failed', diagnostics)
    flat = chains.reshape(-1, 3)
    samples = flat[np.random.permutation(len(flat))[:n]]
    return samples, diagnostics


@torch.no_grad()
def draw_posterior(net, y, n, cfg=None):
    cfg = cfg or SamplingConfig()
    if n < 1 or y.shape[0] != 1:
        raise ValueError('Sampling requires n>=1 and one observation')
    started = time.perf_counter(); net.eval()
    kept = []; total = 0; accepted = 0
    fallback_reason = 'requested_mcmc' if cfg.method == 'mcmc' else None
    while cfg.method != 'mcmc' and accepted < n and total < cfg.rejection_max_draws:
        count = min(cfg.batch_size, cfg.rejection_max_draws-total)
        draws = net.sample(count, context=y).reshape(-1, 3)
        if not torch.isfinite(draws).all():
            raise RuntimeError('nonfinite flow samples')
        valid = draws[((draws >= 0) & (draws <= 1)).all(-1)]
        kept.append(valid); accepted += len(valid); total += count
        if (cfg.method == 'auto' and accepted < n and total >= cfg.probe_draws
                and (accepted == 0 or n/(accepted/total) > cfg.rejection_max_draws)):
            fallback_reason = 'projected_rejection_budget_exceeded'
            break
    base = {'raw_draws': total, 'accepted_draws': accepted,
            'acceptance_rate': accepted/total if total else None}
    if accepted >= n:
        samples = torch.cat(kept)[:n].detach().cpu().numpy()
        return samples, {**base, 'method': 'rejection', 'iid': True,
                         'seconds': time.perf_counter()-started}
    if cfg.method == 'rejection':
        raise SamplingFailure(
            f'prior support sampling failed: {accepted}/{n} after {total} draws', base)
    fallback_reason = fallback_reason or 'rejection_budget_exhausted'
    print(f'    sampling: low prior-support acceptance; MCMC fallback ({fallback_reason})', flush=True)
    try:
        samples, diagnostics = _draw_mcmc(net, y, n, cfg)
    except Exception as exc:
        raise SamplingFailure(str(exc), {**base, 'method': 'mcmc', 'iid': False,
                              'fallback_reason': fallback_reason,
                              'diagnostics': getattr(exc, 'diagnostics', None),
                              'error_type': type(exc).__name__,
                              'seconds': time.perf_counter()-started}) from exc
    return samples, {**base, 'method': 'mcmc', 'iid': False,
                     'fallback_reason': fallback_reason, 'diagnostics': diagnostics,
                     'warmup_steps': cfg.mcmc_warmup, 'thin': cfg.mcmc_thin,
                     'seconds': time.perf_counter()-started}
