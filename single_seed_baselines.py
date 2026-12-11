"""Single-seed Brock--Hommes controls: the unadapted source estimator and SNPE trained from scratch
on the beta=60 target task with the same 2,500 simulations (Appendix A.2 of the paper)."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

from fullft_lora_multiseed_runner import activate_project_package, set_all_seeds

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT
VERSION = 'single-seed-controls-v1'


def task_config(task, project):
    package = project / 'sbi4abm1'
    if task == 'bh':
        return dict(
            checkpoint=package / 'utils/Beta120SNPE/bh_beta120_SNPE_posterior_net.pt',
            observation=package / 'data/BH_Beta60/obs.txt',
            reference=project / 'reference/gt_beta60_posterior.txt',
            simulator_file=package / 'models/BrockHommes.py',
            limits=[(0., 1.), (0., 1.), (0., 1.), (-1., 0.)],
            labels=[r'$g_2$', r'$b_2$', r'$g_3$', r'$b_3$'],
        )
    raise ValueError(f'unknown task: {task}')


def load_task_inputs(task, project):
    if task == 'bh':
        from sbi4abm.utils import io
        from fullft_lora_multiseed_runner import make_obs_tensor, sim_postprocess
        sim, prior, obs, _ = io.load_task('bh_beta60')

        def simulator(theta):
            return sim(theta.detach().cpu().numpy())
    else:
        raise ValueError(f'unknown task: {task}')
    return simulator, prior, make_obs_tensor(obs), sim_postprocess


def fresh_builder(task):
    from sbi4abm.inference import neural
    return neural.create_density_estimator(dict(
        input_dim=1, hidden_dim=32,
        hidden_out_dim=-1, num_layers=2, mlp_dims=16, flavour='gru', N=-1,
    ), 'maf')


def shape_batch(prior, y):
    # Structural initialization only: never simulated training data or evidence.
    # The source restoration below replaces ALL parameters and buffers, including
    # parameter/observation normalization, with the original checkpoint values.
    theta = prior.sample((4,))
    offsets = torch.linspace(-0.01, 0.01, 4).reshape(4, 1, 1)
    return theta, y.expand(4, -1, -1) + offsets


def restore_source(task, checkpoint, prior, y):
    builder, _ = fresh_builder(task)
    net = builder(*shape_batch(prior, y))
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    net.load_state_dict(state, strict=True)
    for name, value in net.state_dict().items():
        if not torch.equal(value, state[name]):
            raise RuntimeError(f'Source checkpoint restoration failed: {name}')
    net.eval()
    return net


def validate_samples(path, count, limits):
    values = np.loadtxt(path, ndmin=2)
    if values.shape != (count, len(limits)) or not np.isfinite(values).all():
        raise ValueError(f'Invalid sample shape or non-finite values: {path}')
    lo, hi = np.asarray(limits).T
    if np.any(values < lo) or np.any(values > hi):
        raise ValueError(f'Samples outside prior support: {path}')
    return values


def matches(metadata, expected):
    return metadata.get('protocol') == expected


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def protocol(args, task, method, config):
    files = {k: {'path': str(config[k]), 'sha256': sha(config[k])}
             for k in ('checkpoint', 'observation', 'reference', 'simulator_file')}
    files['runner_sha256'] = sha(__file__)
    files['training_sha256'] = sha(args.project_root / 'sbi4abm1/inference/neural.py')
    files['snpe_sha256'] = sha(args.project_root / 'sbi4abm1/sbi/inference/snpe/snpe_base.py')
    return dict(
        version=VERSION, task=task, method=method, seed=args.seed,
        n_sims=args.n_sims if method == 'scratch' else [],
        simulation_budget=sum(args.n_sims) if method == 'scratch' else 0,
        posterior_samples=args.posterior_samples, device='cpu',
        z_score_x=True, files=files,
        reference_status='MH reference, reference/gt_beta60_posterior.txt',
    )


def run_one(args, task, method, config):
    out = args.output_root / task / f'seed_{args.seed}' / method
    sample_file, record_file = out / 'samples.txt', out / 'metadata.json'
    expected = protocol(args, task, method, config)
    if sample_file.exists() and record_file.exists() and not args.overwrite:
        record = json.loads(record_file.read_text())
        if not matches(record, expected) or record.get('samples_sha256') != sha(sample_file):
            raise ValueError(f'Existing result has different inputs or settings: {out}')
        validate_samples(sample_file, args.posterior_samples, config['limits'])
        print(f'[reuse] {task} {method}: {sample_file}', flush=True)
        return sample_file
    if args.plot_only:
        raise FileNotFoundError(f'No verified completed output: {out}')

    set_all_seeds(args.seed)
    simulator, prior, y, postprocess = load_task_inputs(task, args.project_root)
    started = time.perf_counter()
    if method == 'no_adaptation':
        from sbi4abm.sbi.inference.posteriors.direct_posterior import DirectPosterior
        net = restore_source(task, config['checkpoint'], prior, y)
        posterior = DirectPosterior('snpe', net, prior, x_shape=y.shape, device='cpu')
        posterior.set_default_x(y)
        set_all_seeds(args.seed)
        with torch.no_grad():
            samples = posterior.sample((args.posterior_samples,))
    else:
        from sbi4abm.inference import neural
        # Fresh builder and embedding per job: no checkpoint is loaded here.
        builder, z_score_x = fresh_builder(task)
        posteriors, samples = neural.sbi_training(
            simulator=simulator, prior=prior, y=y, method='SNPE',
            density_estimator=builder, n_samples=args.posterior_samples,
            n_sims=args.n_sims, sim_postprocess=postprocess,
            sampler=None, num_workers=1, z_score_x=z_score_x, outloc=None,
        )
        posterior = posteriors[-1]
    elapsed = time.perf_counter() - started
    values = samples.detach().cpu().numpy()
    out.mkdir(parents=True, exist_ok=True)
    np.savetxt(sample_file, values)
    validate_samples(sample_file, args.posterior_samples, config['limits'])
    torch.save(posterior.net.state_dict(), out / 'posterior_net.pt')
    # Store the conditioning observation alongside the network.
    np.save(out / 'target_observation.npy', y.numpy())
    record = dict(
        protocol=expected, samples_sha256=sha(sample_file),
        elapsed_seconds=elapsed, python=sys.version, torch=torch.__version__,
        platform=platform.platform(), machine=platform.machine(),
        torch_threads=torch.get_num_threads(),
        timing_scope='setup, training if applicable, and posterior sampling; excludes plots/metrics',
    )
    record_file.write_text(json.dumps(record, indent=2))
    print(f'[completed] {task} {method}: {elapsed:.1f} seconds', flush=True)
    return sample_file


def make_outputs(args, task, method, config, sample_file):
    import matplotlib
    matplotlib.use('Agg')
    from bh_posterior_panels import save_posterior_figure
    from gradspace_v2_analysis import posterior_metrics
    samples = validate_samples(sample_file, args.posterior_samples, config['limits'])
    reference = np.loadtxt(config['reference'], ndmin=2)
    stem = args.output_root / 'figures' / f'{task}_{method}_posterior'
    paths = save_posterior_figure(
        samples=samples, reference_samples=reference,
        labels=config['labels'], limits=config['limits'], title='', output_stem=stem,
    )
    metrics = posterior_metrics(reference, samples, metric_samples=1000, seed=90210 + args.seed)
    (sample_file.parent / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    print(f'[figures] {paths[0]}\n[metrics] {metrics}', flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root', type=Path, default=PROJECT)
    p.add_argument('--output-root', type=Path, default=ROOT / 'outputs/single-seed-baselines')
    p.add_argument('--tasks', nargs='+', choices=['bh'], default=['bh'])
    p.add_argument('--methods', nargs='+', choices=['no_adaptation', 'scratch'],
                   default=['no_adaptation', 'scratch'])
    p.add_argument('--seed', type=int, default=123)
    p.add_argument('--n-sims', type=int, nargs='+', default=[500, 500, 500, 1000])
    p.add_argument('--posterior-samples', type=int, default=10000)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument('--dry-run', action='store_true')
    modes.add_argument('--plot-only', action='store_true')
    p.add_argument('--overwrite', action='store_true')
    args = p.parse_args(argv)
    if args.posterior_samples < 1000 or min(args.n_sims) < 20:
        p.error('Use at least 1000 posterior samples and 20 simulations per round.')
    activate_project_package(args.project_root)
    # Validate every task before launching any training.
    for task in args.tasks:
        config = task_config(task, args.project_root)
        for name in ('checkpoint', 'observation', 'reference', 'simulator_file'):
            if not config[name].is_file():
                raise FileNotFoundError(config[name])
        reference = np.loadtxt(config['reference'], ndmin=2)
        validate_samples(config['reference'], len(reference), config['limits'])
        set_all_seeds(args.seed)
        _, prior, y, _ = load_task_inputs(task, args.project_root)
        net = restore_source(task, config['checkpoint'], prior, y)
        with torch.no_grad():
            probe = net.log_prob(prior.sample((2,)), context=y.expand(2, -1, -1))
        if not torch.isfinite(probe).all():
            raise ValueError('Loaded source posterior returned non-finite log probabilities.')
        print(json.dumps(dict(task=task, status='validated', target_shape=list(y.shape),
                              network_parameters=sum(v.numel() for v in net.parameters()),
                              reference_samples=len(reference))), flush=True)
    if args.dry_run:
        print('Dry run finished. No simulations, training, posterior sampling or figures executed.')
        return 0
    for task in args.tasks:
        config = task_config(task, args.project_root)
        for method in args.methods:
            print(f'\n[{task} / {method} / seed {args.seed}]', flush=True)
            samples = run_one(args, task, method, config)
            make_outputs(args, task, method, config, samples)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
