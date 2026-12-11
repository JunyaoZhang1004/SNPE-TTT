"""Distribution-level checks for low-support posterior sampling."""
import numpy as np
import pytest
import torch
from scipy.stats import truncnorm

PROJECT = str(Path(__file__).resolve().parents[2])


class GaussianFlow(torch.nn.Module):
    def __init__(self, mean):
        super().__init__()
        self.mean = torch.nn.Parameter(torch.tensor(mean), requires_grad=False)
        self.scale = torch.tensor([.25, .12, .1])
        self._embedding_net = torch.nn.Sequential(torch.nn.Flatten(start_dim=1),
                                                 torch.nn.Linear(2, 3, bias=False))
        torch.nn.init.zeros_(self._embedding_net[1].weight)
        self._transform = torch.nn.Identity()

    def sample(self, n, context):
        return torch.distributions.Normal(self.mean+self._embedding_net(context), self.scale).sample((n,)).transpose(0, 1)

    def log_prob(self, theta, context):
        return torch.distributions.Normal(self.mean+self._embedding_net(context), self.scale).log_prob(self._transform(theta)).sum(-1)


def activate():
    from pathlib import Path
    from lf_experiments.models import activate_project
    activate_project(Path(PROJECT))
    torch.set_num_threads(1)


def test_low_support_gaussian_uses_mcmc_and_matches_truncated_target():
    activate()
    from lf_experiments.sampling import SamplingConfig, draw_posterior
    torch.manual_seed(31); np.random.seed(31)
    flow = GaussianFlow([-.8, .6, .7])
    cfg = SamplingConfig(rejection_max_draws=10000, probe_draws=8192,
                         mcmc_draws_per_chain=2000)
    samples, meta = draw_posterior(flow, torch.zeros(1, 2, 1), 1000, cfg)
    assert samples.shape == (1000, 3)
    assert np.isfinite(samples).all() and ((samples >= 0) & (samples <= 1)).all()
    assert meta['method'] == 'mcmc' and meta['iid'] is False
    assert meta['diagnostics']['reliable']
    mean = flow.mean.numpy(); scale = flow.scale.numpy()
    expected = truncnorm.mean((0-mean)/scale, (1-mean)/scale, loc=mean, scale=scale)
    np.testing.assert_allclose(samples.mean(0), expected, atol=.02)
    assert meta['raw_draws'] <= cfg.rejection_max_draws
    assert all(not module.training for module in flow.modules())


def test_efficient_sampling_remains_iid_rejection():
    from lf_experiments.sampling import draw_posterior
    torch.manual_seed(11)
    samples, meta = draw_posterior(GaussianFlow([.5, .5, .5]), torch.zeros(1, 2, 1), 100)
    assert samples.shape == (100, 3)
    assert meta['method'] == 'rejection' and meta['iid'] is True


def test_stuck_or_disagreeing_mcmc_chains_are_not_accepted():
    from lf_experiments.sampling import chain_diagnostics, SamplingConfig
    cfg = SamplingConfig()
    stuck = np.ones((4, 1000, 3)) * .5
    assert not chain_diagnostics(stuck, cfg)['reliable']
    rng = np.random.default_rng(13)
    chains = np.stack([rng.normal(.15+i*.2, .01, size=(1000, 3)) for i in range(4)])
    assert not chain_diagnostics(chains, cfg)['reliable']


def test_strict_rejection_mode_still_reports_exhaustion():
    from lf_experiments.sampling import SamplingConfig, draw_posterior
    cfg = SamplingConfig(method='rejection', rejection_max_draws=10)
    with pytest.raises(RuntimeError, match='prior support sampling failed'):
        draw_posterior(GaussianFlow([-100., .5, .5]), torch.zeros(1, 2, 1), 20, cfg)


def test_mcmc_samples_do_not_get_iid_sbc_ranks():
    from lf_experiments.metrics import sample_metrics
    metrics = sample_metrics(np.random.default_rng(9).random((1000, 3)),
                             np.array([.4, .5, .6]), np.random.default_rng(11), iid=False)
    assert metrics['sbc_valid'] is False
    assert metrics['rank_bins'] is None and metrics['ranks'] is None
    assert metrics['rank_sample_count'] == 0
    assert '90' in metrics['coverage']


def test_trained_checkpoint_survives_sampling_failure(tmp_path, monkeypatch):
    activate()
    from pathlib import Path
    from lf_experiments import training as t
    from lf_experiments.models import Simulator
    sim = Simulator('fw', 'shift', Path(PROJECT))
    theta = np.random.default_rng(12).random((40, 3)).astype('float32')
    x = np.stack([sim.encode(sim.simulate(v, 100+i)) for i, v in enumerate(theta)])
    state = t.initial_state('fw', torch.tensor(theta), torch.tensor(x), seed=11)
    cfg = t.TrainConfig(rounds=(40,), epochs=0, batch_size=10, samples=20)
    def fail(*args, **kwargs):
        raise RuntimeError('forced sampling failure')
    monkeypatch.setattr(t, 'draw_posterior', fail, raising=False)
    with pytest.raises(RuntimeError, match='forced sampling failure'):
        t.fit('fw', 'scratch', state, theta, x, x[0], sim, cfg, 22, tmp_path)
    saved = torch.load(tmp_path/'round_1.pt', weights_only=True)
    assert 'effective_state' in saved and 'optimizer_state' in saved
    assert (tmp_path/'round_1_sampling_failure.json').exists()


def test_fixed_embedding_preserves_density_and_original_network():
    from lf_experiments.sampling import _fixed_context_net
    class EmbeddedFlow(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self._embedding_net = torch.nn.Linear(5, 3)
        def log_prob(self, theta, context):
            return -((theta-self._embedding_net(context))**2).sum(-1)
    torch.manual_seed(5)
    net = EmbeddedFlow().eval()
    embedding = net._embedding_net
    y = torch.rand(1, 5)
    theta = torch.rand(10, 3)
    cached = _fixed_context_net(net, y)
    torch.testing.assert_close(cached.log_prob(theta, y.expand(10, -1)),
                               net.log_prob(theta, y.expand(10, -1)))
    assert net._embedding_net is embedding


def test_summary_excludes_correlated_ranks_and_counts_cases(tmp_path):
    import json
    from lf_experiments.analyze import summarize
    for case, iid in enumerate((True, False)):
        folder = tmp_path/'fw'/'formal'/f'case_{case:03d}'/'seed_123'/'full'
        folder.mkdir(parents=True)
        metrics = {'coverage': {'90': [True]*3}, 'width': {'90': [.1]*3},
                   'rank_bins': [1]*6 if iid else None, 'sbc_valid': iid}
        row = {'model': 'fw', 'stage': 'formal', 'case': case, 'seed': 123,
               'method': 'full', 'status': 'completed', 'nll': -1.,
               'normalization': {'reliable': True}, 'metrics': metrics,
               'energy_score': 1., 'total_seconds': 3.}
        (folder/'result.json').write_text(json.dumps(row))
    summary = summarize(tmp_path)
    assert summary['groups'][0]['iid_sbc_cases'] == 1
    assert summary['groups'][0]['excluded_correlated_sbc_cases'] == 1
    import csv
    with (tmp_path/'sbc_rank_bins.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6 and all(row['cases'] == '1' for row in rows)


def test_unexpected_mcmc_error_preserves_sampling_context(monkeypatch):
    from lf_experiments import sampling as s
    def fail(*args, **kwargs):
        raise ValueError('backend numerical failure')
    monkeypatch.setattr(s, '_draw_mcmc', fail)
    with pytest.raises(s.SamplingFailure, match='backend numerical failure') as caught:
        s.draw_posterior(GaussianFlow([.5]*3), torch.zeros(1, 2, 1), 10,
                         s.SamplingConfig(method='mcmc'))
    assert caught.value.diagnostics['method'] == 'mcmc'
    assert caught.value.diagnostics['fallback_reason'] == 'requested_mcmc'


def test_proposal_sampling_failure_is_persisted_without_job_handler(tmp_path, monkeypatch):
    import json
    activate()
    from pathlib import Path
    from lf_experiments import training as t
    from lf_experiments.models import Simulator
    from lf_experiments.sampling import SamplingFailure
    sim = Simulator('fw', 'shift', Path(PROJECT))
    theta = np.random.default_rng(12).random((40, 3)).astype('float32')
    x = np.stack([sim.encode(sim.simulate(v, 100+i)) for i, v in enumerate(theta)])
    state = t.initial_state('fw', torch.tensor(theta), torch.tensor(x), seed=11)
    cfg = t.TrainConfig(rounds=(40, 40), epochs=0, batch_size=10, samples=20)
    calls = 0
    def sample_then_fail(net, y, count, config):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise SamplingFailure('forced proposal failure', {'method': 'mcmc'})
        return np.random.random((count, 3)).astype('float32'), {
            'method': 'rejection', 'iid': True, 'seconds': 0.,
            'raw_draws': count, 'accepted_draws': count}
    monkeypatch.setattr(t, 'draw_posterior', sample_then_fail)
    with pytest.raises(SamplingFailure, match='forced proposal failure'):
        t.fit('fw', 'scratch', state, theta, x, x[0], sim, cfg, 22, tmp_path)
    assert (tmp_path/'round_1.pt').exists()
    saved = json.loads((tmp_path/'round_2_proposal_sampling_failure.json').read_text())
    assert saved['sampling']['method'] == 'mcmc'
