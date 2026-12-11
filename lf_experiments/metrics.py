"""Prior-coordinate diagnostics; no exact likelihood or reference posterior."""
import numpy as np
from scipy.spatial.distance import pdist
from functools import lru_cache
from itertools import combinations

STAT_NAMES = {
    'fw': ['mean_return', 'sd_return', 'excess_kurtosis', 'acf_abs_1', 'acf_abs_5', 'acf_square_1'],
    'hopfield': ['balanced_triads', 'weight_overlap_correlation', 'mean_abs_weight',
                 'opinion_disagreement', 'observed_flip_0_5', 'observed_flip_5_10',
                 'observed_flip_10_15', 'observed_flip_15_20', 'observed_flip_20_25'],
}


@lru_cache(maxsize=8)
def _unique_triads(n):
    return np.asarray(list(combinations(range(n), 3)), dtype=int).reshape(-1, 3).T


def _corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.size < 2 or np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def summary_stats(model, x, return_flags=False):
    """Statistics of RAW observations; undefined statistics stay NaN and flagged."""
    x = np.asarray(x, dtype=float)
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite raw observations')
    flags = {}
    if model == 'fw':
        r = x.reshape(-1)
        if len(r) != 98:
            raise ValueError('FW statistics require 98 returns')
        sd = float(np.std(r))
        kurt = float(np.mean((r - r.mean()) ** 4) / sd ** 4 - 3) if sd else np.nan
        abs_r, square_r = np.abs(r), r ** 2
        result = np.array([r.mean(), sd, kurt, _corr(abs_r[:-1], abs_r[1:]),
                           _corr(abs_r[:-5], abs_r[5:]), _corr(square_r[:-1], square_r[1:])])
    elif model == 'hopfield':
        if x.ndim != 3 or x.shape[0] != 6 or x.shape[-1] != x.shape[1] + 2:
            raise ValueError('Hopfield statistics require six (N,N+2) snapshots')
        n = x.shape[1]
        w, s = x[-1, :, :n], x[-1, :, n:]
        rows, cols = np.triu_indices(n, k=1)
        signs = np.sign(w)
        i, j, k = _unique_triads(n)
        products = signs[i, j] * signs[i, k] * signs[j, k]
        eligible = products != 0
        flags['zero_triads'] = int(np.count_nonzero(~eligible))
        flags['eligible_triads'] = int(np.count_nonzero(eligible))
        balanced = float(np.mean(products[eligible] > 0)) if eligible.any() else np.nan
        overlap = s @ s.T / s.shape[-1]
        disagreement = float(np.mean(s[rows] != s[cols])) if len(rows) else np.nan
        flips = np.mean(x[1:, :, n:] != x[:-1, :, n:], axis=(1, 2))
        result = np.r_[balanced, _corr(w[rows, cols], overlap[rows, cols]),
                       np.mean(np.abs(w[rows, cols])), disagreement, flips]
    else:
        raise ValueError(f'Unknown model: {model}')
    flags['undefined'] = [name for name, value in zip(STAT_NAMES[model], result) if not np.isfinite(value)]
    return (result, flags) if return_flags else result


def sample_metrics(samples, theta, rng, *, iid=True):
    """Central intervals and six randomized SBC ranks from an iid subset.

    Formal runs use 999 of 5000 draws. Tiny smoke runs may have fewer draws;
    their actual rank sample count is explicit and they are not SBC evidence.
    """
    samples, theta = np.asarray(samples, float), np.asarray(theta, float)
    if samples.ndim != 2 or samples.shape[1] != 3 or len(samples) < 2 or theta.shape != (3,):
        raise ValueError('Expected samples (J,3), J>=2, and theta (3,)')
    if not np.isfinite(samples).all() or not np.isfinite(theta).all():
        raise ValueError('Nonfinite parameter draws/truth')
    if np.any((samples < 0) | (samples > 1)) or np.any((theta < 0) | (theta > 1)):
        raise ValueError('Parameter draws/truth outside [0,1]')
    coverage, width = {}, {}
    for pct in (50, 80, 90, 95):
        alpha = (1 - pct / 100) / 2
        lower, upper = np.quantile(samples, [alpha, 1 - alpha], axis=0)
        coverage[str(pct)] = ((theta >= lower) & (theta <= upper)).tolist()
        width[str(pct)] = (upper - lower).tolist()
    if not iid:
        return {'coverage': coverage, 'width': width, 'ranks': None,
                'rank_bins': None, 'rank_sample_count': 0, 'sbc_valid': False,
                'sbc_exclusion_reason': 'correlated MCMC draws'}
    n_rank = min(999, len(samples))
    subset = samples[rng.choice(len(samples), size=n_rank, replace=False)]
    pairs = [(0, 1), (0, 2), (1, 2)]
    projections = np.column_stack([subset] + [(subset[:, i] + subset[:, j]) / np.sqrt(2) for i, j in pairs])
    truth = np.r_[theta, [(theta[i] + theta[j]) / np.sqrt(2) for i, j in pairs]]
    ranks = []
    for draws, true in zip(projections.T, truth):
        below, ties = int(np.count_nonzero(draws < true)), int(np.count_nonzero(draws == true))
        ranks.append(below + int(rng.integers(ties + 1)))
    return {'coverage': coverage, 'width': width, 'ranks': ranks,
            'rank_bins': [min(9, r * 10 // (n_rank + 1)) for r in ranks],
            'rank_sample_count': n_rank, 'sbc_valid': True}


def energy_score(prediction, observed, scale):
    """Unbiased off-diagonal energy score in a fixed standardized stat space."""
    prediction, observed, scale = (np.asarray(v, float) for v in (prediction, observed, scale))
    if prediction.ndim != 2 or len(prediction) < 2 or observed.shape != (prediction.shape[1],) or scale.shape != observed.shape:
        raise ValueError('Energy score needs (J,D), J>=2, and two (D,) vectors')
    if not all(np.isfinite(v).all() for v in (prediction, observed, scale)) or np.any(scale <= 0):
        raise ValueError('Energy score requires finite statistics and positive fixed scales')
    normalized = prediction / scale
    first = float(np.linalg.norm(normalized - observed / scale, axis=1).mean())
    # pdist holds each unordered pair exactly once; its mean equals the
    # off-diagonal ordered-pair mean with denominator J(J-1).
    return first - .5 * float(pdist(normalized).mean())
