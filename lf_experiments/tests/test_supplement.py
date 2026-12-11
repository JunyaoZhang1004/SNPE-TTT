import importlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch


def module():
    return importlib.import_module('lf_experiments.supplement')


def record(method='full', status='completed', reliable=False):
    norm = dict(mass=.1, relative_se=.02, reliable=reliable)
    density = dict(nll=2., normalization=norm)
    return dict(model='fw', stage='formal', case=0, seed=123, method=method,
                status=status, nll=2., normalization=norm, total_seconds=100.,
                rounds=[dict(round=1, cumulative_simulations=500,
                             simulation_seconds=1., training_seconds_including_basis=5.,
                             proposal_sampling={}, sampling={'seconds': 1.}, density=density)],
                intermediate=[dict(round=1, cumulative_simulations=500, density=density,
                                   metrics={'coverage': {'90': [True, False, True]},
                                            'width': {'90': [.2, .3, .4]}})])


def test_plan_is_read_only_and_selects_only_unreliable_rounds(tmp_path):
    s = module()
    root = tmp_path/'old'
    p = root/'fw/formal/case_000/seed_123/full/result.json'
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps(record()))
    before = p.read_bytes()
    plan = s.build_plan(root, ['formal'])
    assert plan['completed_jobs'] == 1
    assert plan['density_rounds'] == 1
    assert plan['failed_training_jobs'] == 0
    assert p.read_bytes() == before
    assert sorted(root.rglob('*.json')) == [p]


@pytest.mark.parametrize('kind', ['same', 'child', 'parent'])
def test_output_must_not_overlap_input(tmp_path, kind):
    s = module()
    src = tmp_path/'old'
    dst = {'same': src, 'child': src/'new', 'parent': tmp_path}[kind]
    with pytest.raises(ValueError, match='overlap'):
        s.validate_roots(src, dst)


def test_import_is_an_independent_copy_and_resumes_without_overwriting(tmp_path):
    s = module()
    src, dst = tmp_path/'old', tmp_path/'new'
    p = src/'fw/formal/case_000/seed_123/full/result.json'
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps(record()))
    np.save(p.parent/'samples.npy', np.ones((5, 3))*.5)
    s.import_artifacts(src, dst, ['formal'])
    new = dst/p.relative_to(src)
    new.write_text(json.dumps(record(reliable=True)))
    s.import_artifacts(src, dst, ['formal'])
    assert json.loads(new.read_text())['normalization']['reliable']
    assert not json.loads(p.read_text())['normalization']['reliable']
    assert (new.parent/'samples.npy').stat().st_ino != (p.parent/'samples.npy').stat().st_ino


def test_density_update_preserves_runtime_and_updates_final_and_round_fields():
    s = module()
    r = record()
    replacement = dict(nll=-1., normalization=dict(mass=.2, relative_se=.009, reliable=True))
    updated = s.with_density(r, 1, replacement, 7.)
    assert updated['total_seconds'] == 100.
    assert updated['nll'] == -1.
    assert updated['rounds'][0]['density'] == replacement
    assert updated['intermediate'][0]['density'] == replacement
    assert updated['supplement_density_seconds'] == 7.
    assert r['nll'] == 2.


def test_budget_uses_same_cases_across_rounds(tmp_path):
    s = module()
    a = record(reliable=True)
    second = dict(a['intermediate'][0], round=2, cumulative_simulations=1000,
                  density=dict(nll=-3., normalization={'reliable': True}))
    a['intermediate'].append(second)
    a['rounds'].append(dict(a['rounds'][0], round=2, cumulative_simulations=1000))
    b = record(reliable=True)
    b['case'] = 1
    b['intermediate'].append(dict(second, density=dict(nll=100., normalization={'reliable': False})))
    b['rounds'].append(dict(a['rounds'][1]))
    rows = s.budget_summary([a, b])
    assert len(rows) == 2
    assert all(r['common_reliable_cases'] == 1 for r in rows)
    assert [r['common_case_mean_nll'] for r in rows] == [2., -3.]
    assert rows[1]['mean_cumulative_fit_seconds'] == 12.


def test_real_effective_lora_checkpoint_preserves_density(tmp_path):
    s = module()
    from lf_experiments.models import activate_project
    from lf_experiments.training import make_builder, configure_lora, effective_state
    activate_project(Path(__file__).resolve().parents[2])
    torch.set_num_threads(1)
    torch.manual_seed(41)
    theta = torch.rand(40, 3)
    x = torch.randn(40, 98, 1)
    net = make_builder('fw')(theta, x)
    configure_lora(net, 2)
    net.eval()
    p = tmp_path/'round_1.pt'
    torch.save({'effective_state': effective_state(net)}, p)
    restored = s.restore_network(p, theta.numpy(), x.numpy())
    y = x[:1]
    torch.testing.assert_close(net.log_prob(theta[:1], context=y),
                               restored.log_prob(theta[:1], context=y))
    torch.manual_seed(12)
    expected = net.sample(30, context=y)
    torch.manual_seed(12)
    torch.testing.assert_close(restored.sample(30, context=y), expected)


@pytest.mark.parametrize('method', ['scratch', 'full', 'lora', 'grad_fpa', 'grad_pea'])
def test_actual_v2_checkpoint_reconstructs_recorded_nll(method):
    s = module()
    from lf_experiments.models import activate_project
    activate_project(Path(__file__).resolve().parents[2])
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parents[2]/'outputs/fw-paper-target-v2'
    obs, theta, x = s.observation_arrays(root, 'formal', 0)
    directory = root/'fw/formal/case_000/seed_123'/method
    row = json.loads((directory/'result.json').read_text())
    net = s.restore_network(directory/'round_4.pt', theta, x)
    with torch.no_grad():
        logq = float(net.log_prob(torch.tensor(obs['theta'][None], dtype=torch.float32),
                                  context=torch.tensor(obs['y'][None], dtype=torch.float32)))
    assert -logq+np.log(row['normalization']['mass']) == pytest.approx(row['nll'], abs=1e-5)


def test_real_failed_source_and_training_recovery_reuses_data_and_resumes(tmp_path):
    s = module()
    from lf_experiments.models import activate_project, Simulator
    from lf_experiments.training import initial_state, TrainConfig
    from lf_experiments.sampling import SamplingConfig
    from lf_experiments.run import atomic_json, atomic_npz
    project = Path(__file__).resolve().parents[2]
    activate_project(project)
    torch.set_num_threads(1)
    old, new = tmp_path/'old', tmp_path/'new'
    sim = Simulator('fw', 'shift', project)
    rng = np.random.default_rng(12)
    theta = rng.random((40, 3)).astype('float32')
    x = np.stack([sim.encode(sim.simulate(v, 100+i)) for i, v in enumerate(theta)])
    state = initial_state('fw', torch.tensor(theta), torch.tensor(x), 11)
    (old/'fw/source').mkdir(parents=True)
    torch.save({'state': state}, old/'fw/source/source.pt')
    od = old/'fw/observations/formal/case_000'
    truth = np.array([.3, .4, .5])
    raw = sim.simulate(truth, 20)
    atomic_npz(od/'observation.npz', theta=truth, raw=raw, y=sim.encode(raw),
               replicate=sim.simulate(truth, 21))
    atomic_npz(od/'first_round.npz', theta=theta, x=x)
    atomic_json(od/'first_round.json', {'simulation_seconds': 1.})
    atomic_npz(old/'fw/development/shift.npz', scale=np.ones(6), active=np.ones(6, dtype=bool))
    for method, seed in [('source_only', 0), ('full', 123)]:
        row = record(method=method, status='failed')
        row['seed'] = seed
        atomic_json(old/f'fw/formal/case_000/seed_{seed}/{method}/result.json', row)
    s.import_artifacts(old, new, ['formal'])
    cfg = TrainConfig(rounds=(40, 40), source_sims=80, fw_source_rounds=(40, 40),
                      epochs=0, patience=1, batch_size=10, samples=200,
                      norm_min=1000, norm_max=2000, norm_rse=.2,
                      sampling=SamplingConfig(method='rejection'))
    assert s.recover_jobs(new, ['formal'], cfg, project) == 0
    for path, row in s.records(new, ['formal']):
        assert row['status'] == 'completed'
        assert np.load(path.parent/'samples.npy').shape == (200, 3)
        assert row['supplement_origin'] in ('refitted_current_code', 'reevaluated_source')
    before = {str(p): p.read_bytes() for p, _ in s.records(new, ['formal'])}
    assert s.recover_jobs(new, ['formal'], cfg, project) == 0
    assert before == {str(p): p.read_bytes() for p, _ in s.records(new, ['formal'])}
    assert all(r['status'] == 'failed' for _, r in s.records(old, ['formal']))


def test_density_error_is_counted_without_replacing_existing_result(tmp_path, monkeypatch):
    s = module()
    from lf_experiments.run import atomic_json, atomic_npz
    from lf_experiments.training import TrainConfig
    old, new = tmp_path/'old', tmp_path/'new'
    path = new/'fw/formal/case_000/seed_123/full/result.json'
    atomic_json(path, record())
    od = new/'fw/observations/formal/case_000'
    atomic_npz(od/'observation.npz', theta=np.ones(3)*.5, y=np.zeros((98, 1)))
    atomic_npz(od/'first_round.npz', theta=np.ones((40, 3))*.5, x=np.zeros((40, 98, 1)))
    before = path.read_bytes()
    # Missing checkpoint is a real failed restoration, not a numerical success.
    assert s.repair_densities(old, new, ['formal'], TrainConfig()) == 1
    assert path.read_bytes() == before
    event = json.loads((path.parent/'supplement_density_round_1.json').read_text())
    assert event['status'] == 'failed'
