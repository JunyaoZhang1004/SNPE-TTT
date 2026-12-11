from pathlib import Path
import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parents[2]


def api():
    from lf_experiments.models import Simulator, activate_project
    from lf_experiments.metrics import summary_stats, sample_metrics, energy_score
    return Simulator, activate_project, summary_stats, sample_metrics, energy_score


@pytest.mark.parametrize('model,shape', [('fw', (98, 1)), ('hopfield', (6, 50, 52))])
def test_reproducible_simulation_preserves_numpy_stream(model, shape):
    Simulator, *_ = api()
    sim = Simulator(model, 'shift', PROJECT)
    np.random.seed(231)
    state = np.random.get_state()
    a = sim.simulate([.2, .7, .4], 104)
    after = np.random.get_state()
    assert np.array_equal(state[1], after[1]) and state[2:] == after[2:]
    assert a.shape == shape and np.isfinite(a).all()
    assert np.array_equal(a, sim.simulate([.2, .7, .4], 104))
    assert not np.array_equal(a, sim.simulate([.2, .7, .4], 105))


def test_fw_wrapper_matches_legacy_with_explicit_noise_seed():
    Simulator, activate_project, *_ = api()
    activate_project(PROJECT)
    from sbi4abm.models.FrankeWesterhoff import Model
    legacy = Model(flavour='wp')
    legacy.beta = 1.
    np.random.seed(345)
    expected = legacy.simulate([.1, .7, .3], T=100, seed=345)
    actual = Simulator('fw', 'shift', PROJECT).simulate([.1, .7, .3], 345)
    assert np.array_equal(actual[:, 0], expected)


def test_fw_transfer_ends_at_published_wp_settings():
    Simulator, *_ = api()
    source = Simulator('fw', 'source', PROJECT)
    target = Simulator('fw', 'shift', PROJECT)
    control = Simulator('fw', 'control', PROJECT)
    assert source.beta == control.beta == .8
    assert target.beta == 1.
    assert target._model.flavour == 'wp'
    for name, value in {'mu': .01, 'phi': 1., 'chi': .9,
                        'alpha0': 2.1, 'sigmaf': .752}.items():
        assert getattr(target._model, name) == value
    assert target._model.scale == [15000., 1., 5.]
    theta = [.2, .7, .4]
    assert np.array_equal(source.simulate(theta, 345), control.simulate(theta, 345))
    assert not np.array_equal(source.simulate(theta, 345), target.simulate(theta, 345))


def test_hopfield_observation_and_encoding():
    Simulator, *_ = api()
    source, shift = Simulator('hopfield', 'source', PROJECT), Simulator('hopfield', 'shift', PROJECT)
    a, b = source.simulate([.2, .8, .5], 85), shift.simulate([.2, .8, .5], 85)
    original = np.load(PROJECT / 'sbi4abm1/data/Hopfield/small_graph_correct.npy')[0]
    initial = original.astype(float)
    initial[:, :50] = .5 * (initial[:, :50] + initial[:, :50].T)
    np.fill_diagonal(initial[:, :50], 0.)
    initial = initial.astype(np.float32)
    assert np.array_equal(a[0], initial)
    assert source.raw_initial_state_hash != source.initial_state_hash
    assert source.initial_state_preprocessing == 'symmetrize_weights_and_zero_diagonal'
    assert np.array_equal(a[..., -2:], b[..., -2:])
    assert np.array_equal(a[:, :, :50], a[:, :, :50].transpose(0, 2, 1))
    assert np.all(np.diagonal(a[:, :, :50], axis1=1, axis2=2) == 0)
    assert not np.array_equal(a[1:, :, :50], b[1:, :, :50])
    encoded = shift.encode(b)
    assert np.all((encoded[:, :, :50] >= 0) & (encoded[:, :, :50] <= 1))
    assert np.array_equal(encoded[..., -2:], b[..., -2:])
    assert np.all(np.diagonal(encoded[:, :, :50], axis1=1, axis2=2) == 0)
    assert shift.encode(np.stack([b, b])).shape == (2, 6, 50, 52)


def test_invalid_theta_rejected_without_rng_changes():
    Simulator, *_ = api()
    sim = Simulator('fw', 'source', PROJECT)
    with pytest.raises(ValueError, match='theta'):
        sim.simulate([0, 0, 1.1], 0)


def test_legacy_failure_preserves_rng_and_counts_attempt(monkeypatch):
    Simulator, *_ = api()
    sim = Simulator('fw', 'source', PROJECT)
    np.random.seed(643)
    before = np.random.get_state()

    def fail(*args, **kwargs):
        np.random.random(20)
        raise FloatingPointError('deliberate failure')

    monkeypatch.setattr(sim._model, 'simulate', fail)
    with pytest.raises(FloatingPointError, match='deliberate'):
        sim.simulate([.5] * 3, 47)
    after = np.random.get_state()
    assert np.array_equal(before[1], after[1]) and before[2:] == after[2:]
    assert sim.calls == 1


def test_hopfield_uses_physical_rho_and_legacy_dynamics():
    Simulator, activate_project, *_ = api()
    sim = Simulator('hopfield', 'source', PROJECT)
    activate_project(PROJECT)
    from sbi4abm.models.Hopfield import Model
    legacy = Model(N=50, K=2, initial_state=sim.initial_state)
    expected = legacy.simulate([1.5, .7, .4], T=25, seed=845).numpy()[[0, 5, 10, 15, 20, 25]]
    actual = sim.simulate([.3, .7, .4], 845)
    assert np.array_equal(actual[:, :, -2:], expected[:, :, -2:])
    assert np.array_equal(actual[0], expected[0])


def test_statistics_exclude_diagonal_and_count_unique_triads():
    *_, summary_stats, _, _ = api()
    x = np.zeros((6, 3, 5))
    x[:, :, :3] = np.array([[0, 1, 1], [1, 0, -1], [1, -1, 0]])
    x[:, :, -2:] = np.array([[1, 1], [1, -1], [-1, -1]])
    vals, flags = summary_stats('hopfield', x, return_flags=True)
    assert vals.shape == (9,)
    assert vals[0] == 0  # the only unique triad has negative product
    assert vals[2] == 1
    assert vals[3] == pytest.approx(2 / 3)
    assert np.all(vals[4:] == 0)
    assert flags['zero_triads'] == 0


def test_degenerate_statistics_explicitly_flag_undefined_values():
    *_, summary_stats, _, _ = api()
    vals, flags = summary_stats('fw', np.zeros((98, 1)), return_flags=True)
    assert np.isnan(vals[2:]).all()
    assert len(flags['undefined']) == 4


def test_energy_score_uses_offdiagonal_unbiased_pair_term():
    *_, energy_score = api()
    # E|X-y|=1; unbiased E|X-X'|=2 -> ES=0.
    assert energy_score(np.array([[0.], [2.]]), np.array([1.]), np.array([1.])) == 0
    assert energy_score(np.array([[0.], [2.]]), np.array([1.]), np.array([2.])) == 0
    with pytest.raises(ValueError):
        energy_score(np.array([[0.]]), np.array([1.]), np.array([1.]))


def test_sample_metrics_central_intervals_and_rank_bins():
    *_, sample_metrics, _ = api()
    samples = np.tile(np.linspace(0, 1, 5000)[:, None], (1, 3))
    a = sample_metrics(samples, np.array([.5, .5, .5]), np.random.default_rng(2))
    b = sample_metrics(samples, np.array([.5, .5, .5]), np.random.default_rng(2))
    assert a == b
    assert a['coverage']['90'] == [True, True, True]
    assert a['width']['90'] == pytest.approx([.9] * 3)
    assert len(a['ranks']) == 6 and all(0 <= r <= 999 for r in a['ranks'])
    assert a['rank_bins'] == [r // 100 for r in a['ranks']]


def test_sbc_randomizes_ties():
    *_, sample_metrics, _ = api()
    a = sample_metrics(np.ones((5000, 3)) * .5, [.5] * 3, np.random.default_rng(4))
    assert all(0 <= r <= 999 for r in a['ranks'])
    assert any(r > 0 for r in a['ranks'])
