"""Run with python -m lf_experiments.run; completed jobs resume automatically."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
import traceback

import numpy as np
import torch

from .models import Simulator,activate_project
from .metrics import STAT_NAMES,summary_stats,sample_metrics,energy_score
from .training import METHODS,TrainConfig,seed_all,simulate_dataset,train_source,fit,evaluate

WORKSPACE=Path(__file__).resolve().parents[1]
PROJECT=Path(__file__).resolve().parents[1]
PROTOCOL_VERSION='lf-abm-2026-10-01-fw-paper-target-v2'


def stage_info(stage):
    return {'smoke':(1,(123,),10),'pilot':(5,(123,456,789),50),
            'formal':(100,(123,),200),'controls':(30,(123,),200),
            'repeats':(10,(456,789),200)}[stage]


def expand_stages(stage):
    return ('formal','controls','repeats') if stage=='paper' else (stage,)


def case_ids(stage,limit=None):
    ids=sorted(np.random.default_rng(9317).choice(100,10,replace=False).tolist()) if stage=='repeats' else list(range(stage_info(stage)[0]))
    return ids if limit is None else ids[:limit]


def protocol_counts(stage,models=2,trained_methods=5):
    fits=sum(stage_info(s)[0]*len(stage_info(s)[1]) for s in expand_stages(stage))*models*trained_methods
    settings={'control' if s=='controls' else 'shift' for s in expand_stages(stage)}
    return {'trained_jobs':fits,'target_fit_simulations':fits*(80 if stage=='smoke' else 2500),
            'source_simulations':models*(80 if stage=='smoke' else 10000),
            'development_simulations':models*len(settings)*(20 if stage=='smoke' else 2000)}


def seed_for(model,stage,case,seed,stream):
    # Observation and shared first-round streams ignore training seed.
    if stream in ('observation','replicate','first_theta','first_simulations'):
        seed=0
        if stage=='repeats': stage='formal'
    token=f'{PROTOCOL_VERSION}|{model}|{stage}|{case}|{seed}|{stream}'
    return int.from_bytes(hashlib.sha256(token.encode()).digest()[:4],'little')%(2**31-10000)


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False))
    os.replace(temp,path)


def atomic_npz(path,**arrays):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.with_suffix('.tmp').open('wb') as f: np.savez_compressed(f,**arrays)
    os.replace(path.with_suffix('.tmp'),path)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ensure_manifest(root,configuration):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    path=root/'manifest.json'
    if path.exists():
        old=json.loads(path.read_text())
        if old['configuration']!=configuration:
            raise ValueError('Output configuration differs; use a new --output-root. Existing results preserved.')
        return old
    manifest={'configuration':configuration,'created_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),
              'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,
              # Avoid platform.architecture's subprocess fork after native
              # simulator/training threads have initialized on macOS.
              'machine':' '.join(os.uname()),'cpu_count':os.cpu_count()}
    atomic_json(path,manifest);return manifest


def is_complete(directory,samples):
    directory=Path(directory);path=directory/'result.json'
    if not path.exists(): return False
    record=json.loads(path.read_text())
    if record.get('status')!='completed': return False
    sample_path=directory/'samples.npy'
    if not sample_path.exists(): raise ValueError(f'Completed job missing samples: {directory}')
    draws=np.load(sample_path,allow_pickle=False)
    if draws.shape!=(samples,3) or not np.isfinite(draws).all() or ((draws<0)|(draws>1)).any():
        raise ValueError(f'Invalid completed samples: {directory}')
    return True


def development_scales(root,model,setting,sim,smoke):
    path=root/model/'development'/f'{setting}.npz'
    meta=path.with_suffix('.json')
    if path.exists() and meta.exists():
        data=np.load(path,allow_pickle=False)
        return data['scale'],data['active']
    n=20 if smoke else 2000
    rng=np.random.default_rng(seed_for(model,'development',0,0,setting))
    statistics=[];undefined={name:0 for name in STAT_NAMES[model]}
    print(f'[{model}/{setting}] independent development pool: {n} simulations',flush=True)
    for i in range(n):
        raw=sim.simulate(rng.random(3),int(rng.integers(2**31-1)))
        stats,flags=summary_stats(model,raw,return_flags=True)
        statistics.append(stats)
        for name in flags['undefined']: undefined[name]+=1
    statistics=np.asarray(statistics)
    finite=np.isfinite(statistics).all(0)
    scale=np.std(np.where(np.isfinite(statistics),statistics,0),axis=0)
    active=finite & (scale>1e-12)
    if not active.any(): raise RuntimeError('No defined nonconstant development statistics')
    atomic_npz(path,statistics=statistics,scale=scale,active=active)
    atomic_json(meta,{'simulations':n,'undefined_counts':undefined,'stat_names':STAT_NAMES[model],
                      'active_stat_names':np.asarray(STAT_NAMES[model])[active].tolist(),
                      'dropped_stat_names':np.asarray(STAT_NAMES[model])[~active].tolist(),
                      'rule':'drop any statistic undefined in development pool or std<=1e-12'})
    return scale,active


def source_checkpoint(root,model,cfg,project):
    if model == 'fw' and (not cfg.fw_source_rounds or
            any(n <= 0 for n in cfg.fw_source_rounds) or
            sum(cfg.fw_source_rounds) != cfg.source_sims):
        raise ValueError('FW source round budget must equal source_sims')
    directory=root/model/'source';directory.mkdir(parents=True,exist_ok=True)
    checkpoint=directory/'source.pt';metadata=directory/'source.json'
    if checkpoint.exists() and metadata.exists():
        print(f'[{model}] using saved source checkpoint',flush=True)
        return torch.load(checkpoint,map_location='cpu',weights_only=True)['state']
    dataset=directory/'data.npz';source_sim=Simulator(model,'source',project)
    seed=11001 if model=='fw' else 11002
    first_count=cfg.fw_source_rounds[0] if model=='fw' else cfg.source_sims
    source_y=None
    if model=='fw':
        source_obs=directory/'source_observation.npz'
        if not source_obs.exists():
            # Prespecified independent source task, never a target test case.
            rng=np.random.default_rng(seed+20)
            source_truth=rng.random(3)
            source_seed=int(rng.integers(2**31-1))
            source_raw=source_sim.simulate(source_truth,source_seed)
            atomic_npz(source_obs,theta=source_truth,raw=source_raw,
                       y=source_sim.encode(source_raw),seed=source_seed)
        with np.load(source_obs,allow_pickle=False) as saved:
            source_y=saved['y'].copy()
    if dataset.exists():
        saved=np.load(dataset,allow_pickle=False);theta=saved['theta'];x=saved['x'];sim_seconds=0.
    else:
        theta=np.random.default_rng(seed).random((first_count,3)).astype('float32')
        x,sim_seconds=simulate_dataset(source_sim,theta,seed+10)
        atomic_npz(dataset,theta=theta,x=x)
    if len(theta)!=first_count:
        raise ValueError('Saved source first-round budget differs; use a new output directory')
    print(f'[{model}] source training: {cfg.source_sims} simulations; first round {first_count}',flush=True)
    started=time.perf_counter()
    state,rounds=train_source(model,theta,x,cfg,seed,directory,sim=source_sim,y=source_y)
    torch.save({'state':state},directory/'source.tmp')
    os.replace(directory/'source.tmp',checkpoint)
    atomic_json(metadata,{'simulation_budget':sum(v['simulations'] for v in rounds),'seed':seed,
                          'first_round_simulation_seconds':sim_seconds,
                          'simulation_seconds':sim_seconds+sum(v['simulation_seconds'] for v in rounds),
                          'fit_seconds_including_later_simulations':time.perf_counter()-started,'rounds':rounds,
                          'training_mode':'sequential_snpe' if model=='fw' else 'amortised_npe',
                          'beta':source_sim.beta if model=='fw' else None,
                          'source_observation_simulations':1 if model=='fw' else 0,
                          'source_observation_sha256':file_hash(source_obs) if model=='fw' else None,
                          'checkpoint_sha256':file_hash(checkpoint),'data_sha256':file_hash(dataset),
                          'initial_state_hash':source_sim.initial_state_hash,
                          'raw_initial_state_hash':getattr(source_sim,'raw_initial_state_hash',None),
                          'initial_state_preprocessing':getattr(source_sim,'initial_state_preprocessing',None)})
    return state


def observation_data(root,model,stage,case,sim,cfg):
    data_stage='formal' if stage=='repeats' else stage
    directory=root/model/'observations'/data_stage/f'case_{case:03d}'
    obs=directory/'observation.npz';first=directory/'first_round.npz'
    if not obs.exists():
        rng=np.random.default_rng(seed_for(model,stage,case,0,'observation'))
        truth=rng.random(3)
        raw=sim.simulate(truth,int(rng.integers(2**31-1)))
        replicate=sim.simulate(truth,seed_for(model,stage,case,0,'replicate'))
        atomic_npz(obs,theta=truth,raw=raw,replicate=replicate,y=sim.encode(raw))
    if not first.exists():
        theta=np.random.default_rng(seed_for(model,stage,case,0,'first_theta')).random((cfg.rounds[0],3)).astype('float32')
        x,seconds=simulate_dataset(sim,theta,seed_for(model,stage,case,0,'first_simulations'))
        atomic_npz(first,theta=theta,x=x)
        atomic_json(directory/'first_round.json',{'simulation_seconds':seconds,'simulations':len(theta)})
    with np.load(obs,allow_pickle=False) as o,np.load(first,allow_pickle=False) as f:
        return {key:o[key].copy() for key in o.files},f['theta'].copy(),f['x'].copy()


def run_job(root,model,stage,case,training_seed,method,source,obs,theta,x,sim,cfg,ppc,scale,active):
    # Source-only independent of training seed; use its one shared result.
    if method=='source_only':
        training_seed=0
        if stage=='repeats': stage='formal'
    directory=root/model/stage/f'case_{case:03d}'/f'seed_{training_seed}'/method
    if is_complete(directory,cfg.samples):
        print(f'[skip] {model}/{stage}/{case}/{training_seed}/{method}',flush=True);return True
    directory.mkdir(parents=True,exist_ok=True)
    identity={'model':model,'stage':stage,'case':case,'seed':training_seed,'method':method}
    previous=directory/'result.json'
    if previous.exists():
        # Retain failed/interrupted attempts before deterministic job restart.
        atomic_json(directory/f'attempt_{time.time_ns()}.json',json.loads(previous.read_text()))
    atomic_json(directory/'result.json',{**identity,'status':'running'})
    print(f'[run] {model}/{stage}/{case}/{training_seed}/{method}',flush=True)
    started=time.perf_counter();before_calls=sim.calls
    seed=seed_for(model,stage,case,training_seed,'training')
    try:
        result=fit(model,method,source,theta,x,obs['y'],sim,cfg,seed,directory,truth=obs['theta'])
        net=result.pop('net');result.pop('samples',None)
        if method=='source_only':
            evaluated=evaluate(net,torch.from_numpy(obs['y'][None]),obs['theta'],cfg,
                               seed_for(model,stage,case,training_seed,'evaluation'))
            samples=evaluated.pop('samples')
        else:
            final=result['rounds'][-1]
            evaluated={**final['density'],'sampling':final['sampling']}
            samples=np.load(directory/f"round_{final['round']}_samples.npy",allow_pickle=False)
        np.save(directory/'samples.npy',samples)
        metrics=sample_metrics(samples,obs['theta'],np.random.default_rng(seed+6000),
                               iid=evaluated['sampling']['iid'])
        # Per-round central intervals use saved independent draws; normalization
        # at final budget is the primary NLL to keep evaluation cost explicit.
        intermediate=[]
        for r in result['rounds']:
            draws=np.load(directory/f"round_{r['round']}_samples.npy",allow_pickle=False)
            intermediate.append({'round':r['round'],'cumulative_simulations':r['cumulative_simulations'],
                'density':r['density'],
                'sampling':r['sampling'],
                'metrics':sample_metrics(draws,obs['theta'],np.random.default_rng(seed+7000+r['round']),
                                         iid=r['sampling']['iid'])})
        rng=np.random.default_rng(seed_for(model,stage,case,training_seed,'prediction'))
        indices=rng.choice(len(samples),ppc,replace=False)
        predictions=[];flags=[]
        for idx in indices:
            raw=sim.simulate(samples[idx],int(rng.integers(2**31-1)))
            stats,flag=summary_stats(model,raw,return_flags=True);predictions.append(stats);flags.append(flag)
        predictions=np.asarray(predictions)
        observed,observed_flags=summary_stats(model,obs['raw'],return_flags=True)
        withheld,withheld_flags=summary_stats(model,obs['replicate'],return_flags=True)
        valid=np.isfinite(predictions[:,active]).all() and np.isfinite(withheld[active]).all()
        score=energy_score(predictions[:,active],withheld[active],scale[active]) if valid else None
        atomic_npz(directory/'predictive_stats.npz',prediction=predictions,observed=observed,withheld=withheld,active=active,scale=scale)
        elapsed=time.perf_counter()-started
        basis_elements=sum(layer['basis_elements'] for rnd in result.get('subspace_audit',{}).get('rounds',[])
                           for layer in rnd['layers'])
        first_cost=json.loads((root/model/'observations'/('formal' if stage=='repeats' else stage)/f'case_{case:03d}'/'first_round.json').read_text())
        atomic_json(directory/'result.json',{**identity,**result,**evaluated,'status':'completed',
            'samples':cfg.samples,'metrics':metrics,'intermediate':intermediate,'energy_score':score,
            'prediction_count':ppc,'predictive_flags':flags,'observed_flags':observed_flags,
            'replicate_flags':withheld_flags,'predictive_score_valid':bool(valid),
            'normalization_failed':not evaluated['normalization']['reliable'],
            'first_round_shared_simulation_seconds':first_cost['simulation_seconds'] if method!='source_only' else 0.,
            'fit_seconds_excluding_prediction_and_density':sum(r['simulation_seconds']+r['training_seconds_including_basis']+r['proposal_sampling'].get('seconds',0.) for r in result['rounds']),
            'basis_elements_created_all_rounds':basis_elements,
            'actual_simulator_calls_in_job':sim.calls-before_calls,'total_seconds':elapsed,
            'process_cumulative_peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            'saved_file_bytes':sum(p.stat().st_size for p in directory.rglob('*') if p.is_file())})
        print(f'[done] {method}: NLL={evaluated["nll"]}, reliable={evaluated["normalization"]["reliable"]}, {elapsed:.1f}s',flush=True)
        return True
    except Exception as exc:
        atomic_json(directory/'result.json',{**identity,'status':'failed','error':str(exc),
                    'sampling':getattr(exc,'diagnostics',None),
                    'traceback':traceback.format_exc(),'total_seconds':time.perf_counter()-started,
                    'actual_simulator_calls_in_job':sim.calls-before_calls})
        print(traceback.format_exc(),file=sys.stderr,flush=True)
        return False


def parser():
    p=argparse.ArgumentParser(description='Likelihood-free FW/Hopfield sequential SNPE experiments')
    p.add_argument('--stage',choices=['smoke','pilot','formal','controls','repeats','paper'],default='pilot')
    p.add_argument('--models',nargs='+',choices=['fw','hopfield'],default=['fw','hopfield'])
    p.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS))
    p.add_argument('--project-root',type=Path,default=PROJECT)
    p.add_argument('--output-root',type=Path)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--sampling',choices=['auto','rejection','mcmc'],default='auto',
                   help='auto uses diagnosed MCMC when prior-support rejection is inefficient')
    p.add_argument('--case-limit',type=int,help='debug subset; cannot count as complete study')
    p.add_argument('--dry-run',action='store_true')
    return p


def main(argv=None):
    args=parser().parse_args(argv)
    if args.threads<1 or (args.case_limit is not None and args.case_limit<1): raise ValueError('positive threads/case-limit required')
    smoke=args.stage=='smoke'
    cfg=TrainConfig() if not smoke else TrainConfig(rounds=(40,40),source_sims=80,fw_source_rounds=(40,40),epochs=2,
        patience=1,batch_size=10,samples=100,rank=2,basis_batches=2,norm_min=1000,norm_max=10000,norm_rse=.2)
    cfg=replace(cfg,sampling=replace(cfg.sampling,method=args.sampling))
    default_name=('fw-paper-target-smoke-sampling-v3' if smoke else 'fw-paper-target-sampling-v3') if args.models==['fw'] else ('fw-hopfield-smoke-sampling-v3' if smoke else 'fw-hopfield-sampling-v3')
    root=(args.output_root or WORKSPACE/'outputs'/default_name).resolve()
    counts=protocol_counts(args.stage,len(args.models),sum(m!='source_only' for m in args.methods))
    print(json.dumps({'stage':args.stage,'models':args.models,'methods':args.methods,'output':str(root),
                      'planned_counts':counts,'training':asdict(cfg),'case_limit':args.case_limit,
                      'fw_beta':{'source':.8,'target':1.,'control':.8},
                      'source_observation_policy':'independent prior draw, fixed seed 11021'},indent=2),flush=True)
    if args.dry_run: return 0
    torch.set_num_threads(args.threads)
    activate_project(args.project_root)
    hashes={p.name:file_hash(p) for p in Path(__file__).parent.glob('*.py')}
    for p in [WORKSPACE/'gradspace_v2.py', args.project_root/'sbi4abm1/models/FrankeWesterhoff.py',
              args.project_root/'sbi4abm1/models/Hopfield.py',
              args.project_root/'sbi4abm1/sbi/inference/snpe/snpe_base.py',
              args.project_root/'sbi4abm1/sbi/inference/snpe/snpe_c.py',
              args.project_root/'sbi4abm1/data/Hopfield/small_graph_correct.npy']:
        hashes[str(p)]=file_hash(p)
    root.mkdir(parents=True,exist_ok=True)
    import shutil
    print(f'Free disk at output root: {shutil.disk_usage(root).free / 1024**3:.1f} GiB. Hopfield data/checkpoints need substantial space.',flush=True)
    lock=(root/'run.lock').open('a+')
    try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError: raise RuntimeError(f'Another experiment is writing {root}')
    with lock:
        ensure_manifest(root,{'version':PROTOCOL_VERSION,'training':json.loads(json.dumps(asdict(cfg))),
            'project_root':str(args.project_root.resolve()),'threads':args.threads,'code_hashes':hashes,
            'fw_beta':{'source':.8,'target':1.,'control':.8},
            'fw_source_observation_policy':'independent prior draw, fixed seed 11021',
            'hopfield_initial':'symmetrize and zero diagonal before latent simulation',
            'hopfield_graph':'dense Cheb K3 lambda_max2 equivalent symmetric PyG ChebConv'})
        failures=0
        for model in args.models:
            source=source_checkpoint(root,model,cfg,args.project_root)
            for stage in expand_stages(args.stage):
                cases,seeds,ppc=stage_info(stage)
                if args.case_limit is not None: cases=min(cases,args.case_limit)
                setting='control' if stage=='controls' else 'shift'
                sim=Simulator(model,setting,args.project_root)
                scale,active=development_scales(root,model,setting,sim,smoke)
                for case in case_ids(stage,args.case_limit):
                    obs,theta,x=observation_data(root,model,stage,case,sim,cfg)
                    for training_seed in seeds:
                        order=list(args.methods)
                        np.random.default_rng(seed_for(model,stage,case,training_seed,'method_order')).shuffle(order)
                        for method in order:
                            ok=run_job(root,model,stage,case,training_seed,method,source,obs,theta,x,sim,cfg,ppc,scale,active)
                            failures+=not ok
                    from .analyze import summarize
                    summarize(root)
        print(f'Finished requested jobs; failures={failures}. Summary: {root / "summary.json"}',flush=True)
        return 1 if failures else 0


if __name__=='__main__': sys.exit(main())
