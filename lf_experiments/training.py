"""Sequential SNPE-C with auditable, shared adaptation scope.

No exact likelihood is used. Posterior normalization estimates prior-support mass.
"""
from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils import parametrize
from .sampling import SamplingConfig, draw_posterior

from gradspace_v2 import (ParameterRegistry, ReducedCoordinateAdam, SubspaceAudit,
                         eligible_layer_plans, install_pea_adapters)

METHODS = ('source_only', 'scratch', 'full', 'lora', 'grad_fpa', 'grad_pea')


@dataclass(frozen=True)
class TrainConfig:
    rounds: tuple = (500,500,500,1000)
    source_sims: int = 10000
    fw_source_rounds: tuple = (1000,) * 10
    epochs: int = 300
    patience: int = 20
    batch_size: int = 50
    samples: int = 5000
    rank: int = 8
    basis_batches: int = 4
    learning_rate: float = 5e-4
    norm_min: int = 10000
    norm_max: int = 200000
    norm_rse: float = .01
    sampling: SamplingConfig = field(default_factory=SamplingConfig)


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


class SerializableGRU(nn.GRU):
    """Rebuild transient flat-weight cache when copying a parametrized GRU."""
    def __deepcopy__(self,memo):
        # parametrize injects its own deepcopy unless the class defines one.
        # Never copy transient non-leaf tensors or weak refs to another GRU.
        replica=self.__new__(type(self));memo[id(self)]=replica
        state={k:v for k,v in self.__dict__.items()
               if k not in ('_flat_weights','_flat_weight_refs')}
        replica.__dict__=copy.deepcopy(state,memo)
        replica._init_flat_weights()
        return replica

    def forward(self,input,hx=None):
        # Cached parametrized weights must be recomputed for every autograd graph.
        self._init_flat_weights()
        return super().forward(input,hx)

    def __getstate__(self):
        state = super().__getstate__()
        state['_flat_weights'] = []
        return state

    def __setstate__(self, state):
        super().__setstate__(state)
        self._init_flat_weights()


class FWEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.mod=SerializableGRU(1,32,2,batch_first=True)
        self.final=nn.Linear(32,16)

    def forward(self,x):
        out,_=self.mod(x)
        return self.final(out[:,-1])


class DenseChebConv(nn.Module):
    """K=3 symmetric ChebConv, lambda_max=2, for dense 50-node graphs."""
    def __init__(self, inputs, outputs):
        super().__init__()
        self.lins=nn.ModuleList([nn.Linear(inputs,outputs,bias=False) for _ in range(3)])
        self.bias=nn.Parameter(torch.zeros(outputs))

    def forward(self,x,norm):
        t1=-torch.bmm(norm,x)
        t2=-2*torch.bmm(norm,t1)-x
        return self.lins[0](x)+self.lins[1](t1)+self.lins[2](t2)+self.bias


class HopEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        for gate in ('z','r','h'):
            setattr(self,'conv_x_'+gate,DenseChebConv(2,64))
            setattr(self,'conv_h_'+gate,DenseChebConv(64,64))
        self.reduce=nn.Linear(64,1)
        self.mlp=nn.Sequential(nn.Linear(50,32),nn.Linear(32,16),nn.Linear(16,16))

    def forward(self,y):
        h=y.new_zeros((len(y),50,64))
        for step in range(y.shape[1]):
            a=y[:,step,:,:50];x=y[:,step,:,50:]
            d=a.sum(-1).clamp_min(1e-12).rsqrt()
            norm=a*d[:,:,None]*d[:,None,:]
            z=torch.sigmoid(self.conv_x_z(x,norm)+self.conv_h_z(h,norm))
            r=torch.sigmoid(self.conv_x_r(x,norm)+self.conv_h_r(h,norm))
            candidate=torch.tanh(self.conv_x_h(x,norm)+self.conv_h_h(h*r,norm))
            h=z*h+(1-z)*candidate
        return self.mlp(torch.relu(self.reduce(h).squeeze(-1)))


def make_builder(model):
    from sbi4abm.sbi.utils import posterior_nn
    embedding=FWEmbedding() if model=='fw' else HopEmbedding()
    return posterior_nn('maf', z_score_theta=False,z_score_x=False,
                        hidden_features=50,num_transforms=5,embedding_net=embedding)


def initial_state(model,theta,x,seed):
    seed_all(seed)
    return copy.deepcopy(make_builder(model)(theta,x).state_dict())


class LoRA(nn.Module):
    def __init__(self,weight,rank):
        super().__init__()
        self.A=nn.Parameter(torch.randn(rank,weight.shape[1])*0.01)
        self.B=nn.Parameter(torch.zeros(weight.shape[0],rank))

    def forward(self,weight):
        return weight+self.B@self.A


def configure_lora(net,rank):
    plans=eligible_layer_plans(net,rank)
    if not plans: raise ValueError('no eligible matrices for LoRA')
    parameters=dict(net.named_parameters())
    for p in net.parameters(): p.requires_grad=False
    for name,plan in plans.items():
        path,_,attribute=name.rpartition('.')
        module=net.get_submodule(path) if path else net
        adapter=LoRA(parameters[name],plan.local_rank).to(parameters[name].device)
        parametrize.register_parametrization(module,attribute,adapter)
        getattr(module.parametrizations,attribute).original.requires_grad=False
    return list(plans)


def configure_pea(net,theta,x,*,rank,basis_batches,audit=None):
    # MAF contains BatchNorm running statistics. Basis backward passes use the
    # training loss but must not add extra running-stat updates before fitting.
    original_buffers={name:value.detach().clone() for name,value in net.named_buffers()}
    try:
        install_pea_adapters(net,theta,x,rank=rank,basis_batches=basis_batches,audit=audit)
    finally:
        current=dict(net.named_buffers())
        with torch.no_grad():
            for name,value in original_buffers.items(): current[name].copy_(value)


def effective_state(net):
    # Removing parametrizations from a deepcopy mutates its shared dynamic
    # class, deleting properties in the original. Export effective values only.
    state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
    for path,module in net.named_modules():
        if parametrize.is_parametrized(module):
            for name in list(module.parametrizations):
                prefix=(path+'.') if path else ''
                for key in list(state):
                    if key.startswith(prefix+'parametrizations.'+name+'.'): del state[key]
                state[prefix+name]=getattr(module,name).detach().cpu().clone()
    return state


@torch.no_grad()
def draw_bounded(net,y,n,max_draws=2000000,batch_size=4096):
    started=time.perf_counter();net.eval();kept=[];total=0;accepted=0
    while accepted<n and total<max_draws:
        count=min(batch_size,max_draws-total)
        draws=net.sample(count,context=y).reshape(-1,3)
        if not torch.isfinite(draws).all(): raise RuntimeError('nonfinite flow samples')
        valid=draws[((draws>=0)&(draws<=1)).all(-1)]
        kept.append(valid);accepted+=len(valid);total+=count
    if accepted<n: raise RuntimeError(f'prior support sampling failed: {accepted}/{n} after {total} draws')
    samples=torch.cat(kept)[:n].detach().cpu().numpy()
    return samples,{'raw_draws':total,'accepted_draws':accepted,'seconds':time.perf_counter()-started}


@torch.no_grad()
def estimate_support_mass(net,y,min_draws=10000,max_draws=200000,relative_se=.01,batch_size=4096):
    net.eval();started=time.perf_counter();n=0;k=0;rse=float('inf')
    while n<max_draws:
        count=min(batch_size,max_draws-n)
        draws=net.sample(count,context=y).reshape(-1,3)
        if not torch.isfinite(draws).all(): raise RuntimeError('nonfinite normalization samples')
        k+=int(((draws>=0)&(draws<=1)).all(-1).sum());n+=count
        mass=k/n
        # Jeffreys smoothing for uncertainty only: avoid zero-SE at k=0 or k=n.
        p=(k+.5)/(n+1)
        rse=float(np.sqrt(p*(1-p)/n)/max(mass,1/n))
        if n>=min_draws and k>0 and rse<=relative_se: break
    return {'mass':k/n,'relative_se':rse,'reliable':k>0 and rse<=relative_se,
            'raw_draws':n,'accepted_draws':k,'seconds':time.perf_counter()-started}


def evaluate(net,y,truth,cfg,seed):
    seed_all(seed)
    samples,sampling=draw_posterior(net,y,cfg.samples,cfg.sampling)
    # independent stream from posterior draws used in SBC/coverage.
    density=score_density(net,y,truth,cfg,seed+1)
    return {'samples':samples,'sampling':sampling,**density}


def score_density(net,y,truth,cfg,seed):
    seed_all(seed)
    normalization=estimate_support_mass(net,y,cfg.norm_min,cfg.norm_max,cfg.norm_rse)
    with torch.no_grad():
        logq=float(net.log_prob(torch.tensor(np.asarray(truth)[None],dtype=torch.float32),context=y))
    nll=-logq+np.log(normalization['mass']) if normalization['mass']>0 else None
    return {'nll':float(nll) if nll is not None and np.isfinite(nll) else None,
            'normalization':normalization}


def simulate_dataset(sim,theta,seed):
    rng=np.random.default_rng(seed)
    xs=[];started=time.perf_counter()
    for i,u in enumerate(np.asarray(theta)):
        xs.append(sim.encode(sim.simulate(u,int(rng.integers(0,2**31-1)))))
        if (i+1)%500==0: print(f'    simulated {i+1}/{len(theta)}',flush=True)
    return np.stack(xs).astype('float32'),time.perf_counter()-started


def fit(model,method,source_state,first_theta,first_x,y,sim,cfg,seed,directory,truth=None):
    """Restart each observation from fixed source; target data alone form the pool."""
    from sbi4abm.sbi.inference import SNPE
    from sbi4abm.sbi.utils import BoxUniform
    from torch.utils.tensorboard import SummaryWriter
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    y=torch.as_tensor(np.asarray(y)[None],dtype=torch.float32)
    theta=torch.as_tensor(first_theta,dtype=torch.float32)
    x=torch.as_tensor(first_x,dtype=torch.float32)
    seed_all(seed)
    if method=='source_only':
        net=make_builder(model)(theta,x);net.load_state_dict(source_state);net.eval()
        return {'net':net,'rounds':[],'simulation_budget':0,'trainable_parameters':0}
    if method not in METHODS: raise ValueError(method)
    audit=SubspaceAudit();registry=ParameterRegistry();scope={};basis_seconds=[0.]
    builder=make_builder(model)
    def build(batch_theta,batch_x):
        net=builder(batch_theta,batch_x)
        if method!='scratch': net.load_state_dict(source_state)
        if method in ('lora','grad_fpa','grad_pea'):
            plans=eligible_layer_plans(net,cfg.rank)
            scope.update({name:plan.to_dict() for name,plan in plans.items()})
            if method=='lora': configure_lora(net,cfg.rank)
            elif method=='grad_fpa':
                for name,p in net.named_parameters(): p.requires_grad=name in plans
                registry.bind((name,p) for name,p in net.named_parameters() if name in plans)
            else:
                started=time.perf_counter()
                # Builder receives training-only first-round prior rows from SBI.
                rows=min(len(batch_theta),cfg.basis_batches*cfg.batch_size)
                configure_pea(net,batch_theta[:rows],batch_x[:rows],rank=cfg.rank,
                                     basis_batches=cfg.basis_batches,audit=audit)
                basis_seconds[0]+=time.perf_counter()-started
        return net
    prior=BoxUniform(torch.zeros(3),torch.ones(3))
    writer=SummaryWriter(str(directory/'training_log'))
    inference=SNPE(prior=prior,density_estimator=build,show_progress_bars=False,summary_writer=writer)
    proposal=None;records=[];cumulative=0
    class TimedReducedAdam(ReducedCoordinateAdam):
        def step(self,closure=None):
            computing_basis=any('basis' not in self.state[p] for group in self.param_groups
                                for p in group['params'] if p.requires_grad)
            started=time.perf_counter()
            value=super().step(closure)
            if computing_basis: basis_seconds[0]+=time.perf_counter()-started
            return value
    def reduced_optimizer(params,**kwargs):
        return TimedReducedAdam(params,lr=cfg.learning_rate,rank=cfg.rank,
                                     basis_batches=cfg.basis_batches,registry=registry,audit=audit)
    try:
        for r,count in enumerate(cfg.rounds):
            previous_basis_seconds=basis_seconds[0]
            sim_seconds=0.;proposal_sampling={}
            if r:
                seed_all(seed+1000+r)
                try:
                    proposed,proposal_sampling=draw_posterior(proposal.net,y,count,cfg.sampling)
                except Exception as exc:
                    from .run import atomic_json
                    atomic_json(directory/f'round_{r+1}_proposal_sampling_failure.json',
                        {'error':str(exc),'sampling':getattr(exc,'diagnostics',None),
                         'previous_checkpoint':f'round_{r}.pt'})
                    raise
                simulated,sim_seconds=simulate_dataset(sim,proposed,seed+2000+r)
                theta=torch.from_numpy(proposed);x=torch.from_numpy(simulated)
            if len(theta)!=count: raise ValueError('first dataset does not match round budget')
            if not torch.isfinite(x).all(): raise RuntimeError('invalid simulation; no replacement allowed')
            np.savez_compressed(directory/f'round_{r+1}_data.npz',theta=theta.numpy(),x=x.numpy())
            seed_all(seed+3000+r)
            inference.append_simulations(theta,x,proposal=proposal)
            started=time.perf_counter()
            net=inference.train(num_atoms=10,training_batch_size=cfg.batch_size,
                learning_rate=cfg.learning_rate,validation_fraction=.1,stop_after_epochs=cfg.patience,
                max_num_epochs=max(0,cfg.epochs-1),clip_max_norm=5.,exclude_invalid_x=False,
                resume_training=False,z_score_x=False,
                optimizer=reduced_optimizer if method=='grad_fpa' else None)
            training_seconds=time.perf_counter()-started
            # The vendored loop exits at an epoch cap before restoring its best
            # state. Restore a saved better validation epoch explicitly.
            if (np.isfinite(inference._best_val_log_prob)
                    and inference._best_val_log_prob>inference._val_log_prob):
                inference._neural_net.load_state_dict(inference._best_model_state_dict)
                net=copy.deepcopy(inference._neural_net)
            # Preserve this trained round even if sampling/evaluation fails.
            checkpoint=directory/f'round_{r+1}.pt'
            temporary=checkpoint.with_suffix('.pt.tmp')
            torch.save({'effective_state':effective_state(net),'training_state':net.state_dict(),
                        'train_indices':inference.train_indices,'val_indices':inference.val_indices,
                        'optimizer_state':inference.optimizer.state_dict()},temporary)
            temporary.replace(checkpoint)
            proposal=inference.build_posterior(net).set_default_x(y)
            seed_all(seed+4000+r)
            try:
                draws,sampling=draw_posterior(net,y,cfg.samples,cfg.sampling)
            except Exception as exc:
                from .run import atomic_json
                atomic_json(directory/f'round_{r+1}_sampling_failure.json',
                    {'error':str(exc),'sampling':getattr(exc,'diagnostics',None),
                     'checkpoint':checkpoint.name})
                raise
            np.save(directory/f'round_{r+1}_samples.npy',draws)
            density=score_density(net,y,truth,cfg,seed+5000+r) if truth is not None else None
            cumulative+=count
            optimizer_elements=sum(v.numel() for state in inference.optimizer.state.values()
                                   for v in state.values() if torch.is_tensor(v))
            records.append({'round':r+1,'simulations':count,'cumulative_simulations':cumulative,
                'simulation_seconds':sim_seconds,'proposal_sampling':proposal_sampling,
                'training_seconds_including_basis':training_seconds,'basis_compute_seconds':basis_seconds[0]-previous_basis_seconds,
                'epochs':inference.epoch,'sampling':sampling,'optimizer_tensor_elements':optimizer_elements,
                'training_minibatch_steps':inference.epoch*(len(inference.train_indices)//min(cfg.batch_size,len(inference.train_indices))),
                'density':density,
                'trainable_parameters':sum(p.numel() for p in inference._neural_net.parameters() if p.requires_grad),
                'train_rows':len(inference.train_indices),'validation_rows':len(inference.val_indices)})
            print(f'    {method} round {r+1}/{len(cfg.rounds)}: {cumulative} simulations, {training_seconds:.1f}s training',flush=True)
        return {'net':net,'samples':draws,'rounds':records,'simulation_budget':cumulative,
                'eligible_layers':scope,'subspace_audit':audit.to_dict(),
                'trainable_parameters':records[-1]['trainable_parameters']}
    finally:
        writer.close()


def train_source(model,theta,x,cfg,seed,directory,sim=None,y=None):
    from dataclasses import replace
    if model == 'fw':
        if sum(cfg.fw_source_rounds) != cfg.source_sims:
            raise ValueError('FW source round budget must equal source_sims')
        if sim is None or y is None:
            raise ValueError('Sequential FW source training needs source simulator and observation')
        source_cfg=replace(cfg,rounds=cfg.fw_source_rounds)
    else:
        # Hopfield source protocol is unchanged by the FW revision.
        source_cfg=replace(cfg,rounds=(len(theta),))
        y=x[0]
    state=initial_state(model,torch.from_numpy(theta[:10]),torch.from_numpy(x[:10]),seed)
    result=fit(model,'scratch',state,theta,x,y,sim,source_cfg,seed,directory)
    return effective_state(result['net']),result['rounds']
