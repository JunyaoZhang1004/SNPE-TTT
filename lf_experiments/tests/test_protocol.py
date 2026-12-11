import importlib.util
import json

import pytest

def runner():
    assert importlib.util.find_spec('lf_experiments.run') is not None, 'runner required'
    from lf_experiments import run
    return run

def test_stages_and_seed_independence():
    r=runner()
    assert r.stage_info('pilot')==(5,(123,456,789),50)
    assert r.stage_info('formal')==(100,(123,),200)
    assert r.stage_info('controls')==(30,(123,),200)
    assert r.stage_info('repeats')==(10,(456,789),200)
    assert r.protocol_counts('paper',2,5)['target_fit_simulations']==3750000
    assert r.protocol_counts('pilot',1,5)['development_simulations']==2000
    assert r.protocol_counts('smoke',1,5)['development_simulations']==20
    assert r.protocol_counts('paper',1,5)['development_simulations']==4000
    assert r.seed_for('fw','formal',0,123,'observation')!=r.seed_for('fw','formal',0,123,'training')
    assert r.seed_for('fw','repeats',0,789,'observation')==r.seed_for('fw','formal',0,123,'observation')
    assert r.seed_for('fw','pilot',0,123,'observation')!=r.seed_for('fw','formal',0,123,'observation')
    assert len(r.case_ids('repeats'))==10
    assert r.case_ids('repeats')!=list(range(10))
    assert r.case_ids('repeats',2)==r.case_ids('repeats')[:2]

def test_manifest_rejects_incompatible_resume(tmp_path):
    r=runner()
    r.ensure_manifest(tmp_path,{'rank':8})
    before=(tmp_path/'manifest.json').stat().st_mtime_ns
    r.ensure_manifest(tmp_path,{'rank':8})
    assert (tmp_path/'manifest.json').stat().st_mtime_ns==before
    with pytest.raises(ValueError,match='configuration'):
        r.ensure_manifest(tmp_path,{'rank':4})


def test_manifest_machine_metadata_does_not_spawn_after_training(tmp_path,monkeypatch):
    import platform
    def unsafe_architecture(*args,**kwargs):
        raise RuntimeError('architecture may fork after native training threads')
    monkeypatch.setattr(platform,'architecture',unsafe_architecture)
    manifest=runner().ensure_manifest(tmp_path,{'protocol':'fw-v2'})
    assert manifest['machine']

def test_completion_validates_saved_draws(tmp_path):
    r=runner()
    import numpy as np
    r.atomic_json(tmp_path/'result.json',{'status':'completed','samples':4})
    np.save(tmp_path/'samples.npy',np.ones((4,3))*.5)
    assert r.is_complete(tmp_path,4)
    np.save(tmp_path/'samples.npy',np.ones((4,3))*2)
    with pytest.raises(ValueError,match='samples'):
        r.is_complete(tmp_path,4)

def test_analysis_does_not_pool_training_repeats(tmp_path):
    assert importlib.util.find_spec('lf_experiments.analyze') is not None, 'analysis required'
    from lf_experiments.analyze import summarize
    for stage in ('formal','repeats'):
        p=tmp_path/'fw'/stage/'case_000'/'seed_123'/'full'
        p.mkdir(parents=True)
        data={'model':'fw','stage':stage,'case':0,'seed':123,'method':'full','status':'completed',
              'nll':-1.,'normalization':{'reliable':True},'metrics':{'coverage':{'90':[True,True,True]},'width':{'90':[.1,.1,.1]},'rank_bins':[1,2,3,4,5,6]},'energy_score':1.,'total_seconds':3.}
        (p/'result.json').write_text(json.dumps(data))
    summary=summarize(tmp_path)
    assert len(summary['groups'])==2
    assert all(g['cases']==1 for g in summary['groups'])


def test_fw_source_is_sequential_and_records_independent_source_observation(tmp_path):
    import numpy as np
    import torch
    from lf_experiments.training import TrainConfig
    r = runner()
    torch.set_num_threads(1)
    cfg = TrainConfig(source_sims=80, fw_source_rounds=(40,40), epochs=0,
                      patience=1, batch_size=10, samples=20)
    state = r.source_checkpoint(tmp_path, 'fw', cfg, r.PROJECT)
    directory = tmp_path/'fw'/'source'
    meta = json.loads((directory/'source.json').read_text())
    assert meta['beta'] == .8
    assert meta['training_mode'] == 'sequential_snpe'
    assert meta['simulation_budget'] == 80
    assert [v['simulations'] for v in meta['rounds']] == [40,40]
    assert meta['rounds'][-1]['cumulative_simulations'] == 80
    with np.load(directory/'data.npz') as first:
        assert first['theta'].shape == (40,3)
    with np.load(directory/'source_observation.npz') as obs:
        assert obs['theta'].shape == (3,)
        from lf_experiments.models import Simulator
        sim = Simulator('fw','source',r.PROJECT)
        np.testing.assert_array_equal(obs['y'], sim.encode(sim.simulate(obs['theta'],int(obs['seed']))))
    before = (directory/'source.pt').stat().st_mtime_ns
    again = r.source_checkpoint(tmp_path,'fw',cfg,r.PROJECT)
    assert (directory/'source.pt').stat().st_mtime_ns == before
    for key in state:
        torch.testing.assert_close(state[key],again[key])


def test_fw_source_budget_rejects_mismatched_rounds(tmp_path):
    from lf_experiments.training import TrainConfig
    r = runner()
    cfg = TrainConfig(source_sims=80,fw_source_rounds=(40,))
    with pytest.raises(ValueError,match='source.*budget'):
        r.source_checkpoint(tmp_path,'fw',cfg,r.PROJECT)
