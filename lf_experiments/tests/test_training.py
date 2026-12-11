import copy
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

PROJECT = Path(__file__).resolve().parents[2]

def training():
    assert importlib.util.find_spec('lf_experiments.training') is not None, 'training module is required'
    from lf_experiments import training as t
    return t

def test_lora_gru_identity_copy_and_gradients():
    t = training()
    torch.manual_seed(123)
    net = t.FWEmbedding()
    x = torch.randn(4,98,1)
    before = net(x).detach().clone()
    names = t.configure_lora(net, 8)
    assert any('weight_hh' in name for name in names)
    torch.testing.assert_close(net(x), before)
    cloned = copy.deepcopy(net)
    torch.testing.assert_close(cloned(x), before)
    cloned(x).sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for n,p in cloned.named_parameters() if '.B' in n)

def test_effective_state_keeps_original_and_copy_callable():
    t=training();net=t.FWEmbedding();t.configure_lora(net,2)
    copied=copy.deepcopy(net);x=torch.randn(2,98,1)
    expected=net(x).detach().clone()
    state=t.effective_state(net)
    torch.testing.assert_close(net(x),expected)
    torch.testing.assert_close(copied(x),expected)
    plain=t.FWEmbedding();plain.load_state_dict(state)
    torch.testing.assert_close(plain(x),expected)

def test_pea_basis_does_not_modify_source_buffers():
    t=training()
    assert hasattr(t,'configure_pea'), 'PEA must restore pre-basis running statistics'
    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__();self.linear=torch.nn.Linear(20,20);self.bn=torch.nn.BatchNorm1d(20)
        def log_prob(self,theta,context): return -((self.bn(self.linear(context))-theta)**2).mean(-1)
    net=Net();before={n:b.clone() for n,b in net.named_buffers()}
    t.configure_pea(net,torch.randn(20,20),torch.randn(20,20),rank=2,basis_batches=2)
    for name,buffer in before.items(): torch.testing.assert_close(dict(net.named_buffers())[name],buffer)

def test_dense_cheb_matches_pyg():
    t = training()
    from torch_geometric.nn import ChebConv
    torch.manual_seed(12)
    n=7
    a=torch.rand(n,n);a=(a+a.T)/2;a.fill_diagonal_(0)
    x=torch.randn(n,4)
    legacy=ChebConv(4,8,K=3)
    dense=t.DenseChebConv(4,8)
    with torch.no_grad():
        for i in range(3): dense.lins[i].weight.copy_(legacy.lins[i].weight)
        dense.bias.copy_(legacy.bias)
    degree=a.sum(-1).clamp_min(1e-12).rsqrt()
    norm=a*degree[:,None]*degree[None,:]
    edges=a.nonzero().T
    expected=legacy(x,edges,a[edges[0],edges[1]])
    torch.testing.assert_close(dense(x[None],norm[None])[0],expected,atol=1e-5,rtol=1e-5)

def test_bounded_sampling_and_normalization():
    t=training()
    class Flow(torch.nn.Module):
        def sample(self,n,context): return torch.rand(1,n,3)*2
        def log_prob(self,theta,context): return torch.full((len(theta),),-3*np.log(2))
    flow=Flow(); y=torch.zeros(1,2,1)
    s,meta=t.draw_bounded(flow,y,40,max_draws=10000)
    assert s.shape==(40,3) and ((s>=0)&(s<=1)).all()
    torch.manual_seed(31)
    z=t.estimate_support_mass(flow,y,min_draws=10000,max_draws=200000,relative_se=.02)
    assert z['reliable'] and abs(z['mass']-.125)<.008
    with pytest.raises(RuntimeError,match='support'):
        t.draw_bounded(flow,y,40,max_draws=1)

@pytest.mark.parametrize('method',['scratch','full','lora','grad_fpa','grad_pea'])
def test_real_two_round_fw_job(tmp_path,method):
    t=training()
    from lf_experiments.models import activate_project, Simulator
    activate_project(PROJECT)
    cfg=t.TrainConfig(rounds=(40,40),source_sims=40,epochs=0,patience=1,batch_size=10,samples=20,rank=2,basis_batches=2,norm_min=1000,norm_max=2000,norm_rse=.2)
    sim=Simulator('fw','shift',PROJECT)
    rng=np.random.default_rng(12)
    theta=rng.random((40,3)).astype('float32')
    x=np.stack([sim.encode(sim.simulate(v,100+i)) for i,v in enumerate(theta)])
    state=t.initial_state('fw',torch.tensor(theta),torch.tensor(x),seed=11)
    y=sim.encode(sim.simulate([.3,.4,.5],20))
    result=t.fit('fw',method,state,theta,x,y,sim,cfg,22,tmp_path,truth=np.array([.3,.4,.5]))
    assert len(result['rounds'])==2
    assert result['samples'].shape==(20,3)
    assert result['rounds'][1]['cumulative_simulations']==80
    assert (tmp_path/'round_2.pt').exists()
    assert all('normalization' in point['density'] for point in result['rounds'])
