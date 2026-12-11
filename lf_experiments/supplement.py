"""Repair saved FW v2 evaluations and recover failed jobs in a separate directory.

Completed networks are never fitted again. A recovered job is a current-code
refit, and is labelled accordingly rather than silently described as pure v2.
"""
from __future__ import annotations

import argparse
import copy
import csv
from dataclasses import asdict, fields, replace
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

import numpy as np
import torch
from gradspace_v2 import MatrixBasis

from .analyze import summarize
from .models import Simulator, activate_project
from .run import (PROJECT, WORKSPACE, atomic_json, ensure_manifest, file_hash,
                  is_complete, run_job, seed_for, stage_info)
from .sampling import SamplingConfig, _fixed_context_net
from .training import TrainConfig, make_builder, score_density

STAGES = ('formal', 'controls', 'repeats', 'pilot')


def validate_roots(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError('Input/output roots overlap; use a separate sibling output directory')


def records(root, stages):
    found = []
    for stage in stages:
        for path in sorted((Path(root)/'fw'/stage).glob('case_*/seed_*/*/result.json')):
            row = json.loads(path.read_text())
            if row['model'] != 'fw' or row['stage'] != stage:
                raise ValueError(f'Unexpected record identity: {path}')
            found.append((path, row))
    return found


def needs_density(density):
    return (not density.get('normalization', {}).get('reliable', False)
            or density.get('nll') is None or not np.isfinite(density['nll']))


def density_targets(row):
    if row.get('status') != 'completed':
        return []
    if row['method'] == 'source_only':
        return [0] if needs_density(row) else []
    targets = {int(p['round']) for p in row.get('intermediate', [])
               if needs_density(p.get('density') or {})}
    for point in row.get('rounds', []):
        if needs_density(point.get('density') or {}):
            targets.add(int(point['round']))
    if needs_density(row):
        targets.add(max(int(p['round']) for p in row['rounds']))
    return sorted(targets)


def build_plan(root, stages):
    rows = [r for _, r in records(root, stages)]
    completed = [r for r in rows if r['status'] == 'completed']
    failed = [r for r in rows if r['status'] != 'completed']
    return dict(jobs=len(rows), completed_jobs=len(completed),
                completed_unreliable_final_nll=sum(needs_density(r) for r in completed),
                density_jobs=sum(bool(density_targets(r)) for r in completed),
                density_rounds=sum(len(density_targets(r)) for r in completed),
                failed_source_only_jobs=sum(r['method'] == 'source_only' for r in failed),
                failed_training_jobs=sum(r['method'] != 'source_only' for r in failed),
                running_input_jobs=sum(r['status'] == 'running' for r in rows))


def copy_once(source, destination):
    destination = Path(destination)
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name+'.import.tmp')
    shutil.copyfile(source, temporary)
    os.replace(temporary, destination)


def import_artifacts(source, output, stages):
    """Independent copies only; no hardlinks and no overwriting repaired rows."""
    source, output = Path(source), Path(output)
    for directory in ('source', 'development', 'observations'):
        for p in sorted((source/'fw'/directory).rglob('*')):
            if p.is_file() and p.suffix in ('.npz', '.json', '.pt'):
                # Source later-round checkpoints are unnecessary for recovery.
                if directory == 'source' and p.name not in (
                        'source.pt', 'source.json', 'data.npz', 'source_observation.npz'):
                    continue
                copy_once(p, output/p.relative_to(source))
    for path, row in records(source, stages):
        destination = output/path.relative_to(source)
        if destination.exists():
            continue
        # Copy samples before publishing completed status so interrupted import
        # can safely resume. No fitting checkpoints are duplicated.
        for name in ('samples.npy', 'predictive_stats.npz'):
            p = path.parent/name
            if p.exists():
                copy_once(p, destination.parent/name)
        imported = copy.deepcopy(row)
        imported['supplement_origin'] = 'copied_v2'
        imported['supplement_input_result_sha256'] = file_hash(path)
        atomic_json(destination, imported)


def restore_network(checkpoint, theta, x):
    net = make_builder('fw')(torch.as_tensor(theta, dtype=torch.float32),
                             torch.as_tensor(x, dtype=torch.float32))
    # FPA checkpoints also contain optimizer basis metadata. Allow only that
    # local tensor dataclass, retaining PyTorch's restricted weights loader.
    with torch.serialization.safe_globals([MatrixBasis]):
        payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    state = payload.get('effective_state', payload.get('state'))
    if state is None:
        raise ValueError(f'Checkpoint has no effective or source state: {checkpoint}')
    net.load_state_dict(state, strict=True)
    net.eval()
    return net


def with_density(row, round_number, density, seconds):
    updated = copy.deepcopy(row)
    for point in updated.get('rounds', []) + updated.get('intermediate', []):
        if point['round'] == round_number:
            point['density'] = copy.deepcopy(density)
    final_round = max((p['round'] for p in updated.get('rounds', [])), default=0)
    if round_number == final_round:
        updated.update(copy.deepcopy(density))
        updated['normalization_failed'] = not density['normalization']['reliable']
    updated['supplement_density_seconds'] = updated.get('supplement_density_seconds', 0.)+seconds
    return updated


def observation_arrays(root, stage, case):
    data_stage = 'formal' if stage == 'repeats' else stage
    directory = Path(root)/'fw'/'observations'/data_stage/f'case_{case:03d}'
    with np.load(directory/'observation.npz', allow_pickle=False) as f:
        observation = {k: f[k].copy() for k in f.files}
    with np.load(directory/'first_round.npz', allow_pickle=False) as f:
        theta, x = f['theta'].copy(), f['x'].copy()
    return observation, theta, x


def budget_summary(rows):
    groups = {}
    for row in rows:
        if row.get('status') == 'completed' and row.get('intermediate'):
            groups.setdefault((row['stage'], row['seed'], row['method']), []).append(row)
    result = []
    for (stage, seed, method), group in sorted(groups.items()):
        rounds = sorted({p['round'] for r in group for p in r['intermediate']})
        common = [r for r in group if {p['round'] for p in r['intermediate']} == set(rounds)
                  and all(not needs_density(p.get('density') or {}) for p in r['intermediate'])]
        for number in rounds:
            points = [(r, next(p for p in r['intermediate'] if p['round'] == number))
                      for r in group if any(p['round'] == number for p in r['intermediate'])]
            common_points = [next(p for p in r['intermediate'] if p['round'] == number)
                             for r in common]
            costs = [r.get('first_round_shared_simulation_seconds', 0.) + sum(
                p['simulation_seconds']+p['training_seconds_including_basis']
                +p.get('proposal_sampling', {}).get('seconds', 0.)
                for p in r['rounds'] if p['round'] <= number) for r, _ in points]
            covers = np.mean([p['metrics']['coverage']['90'] for _, p in points], axis=0)
            widths = np.mean([p['metrics']['width']['90'] for _, p in points], axis=0)
            item = dict(stage=stage, seed=seed, method=method, round=number,
                        cumulative_simulations=points[0][1]['cumulative_simulations'],
                        completed_cases=len(points), common_reliable_cases=len(common),
                        common_case_mean_nll=float(np.mean([p['density']['nll'] for p in common_points]))
                        if common_points else None,
                        mean_cumulative_fit_seconds=float(np.mean(costs)),
                        mean_cumulative_sampling_seconds=float(np.mean([sum(
                            p.get('sampling', {}).get('seconds', 0.) for p in r['rounds']
                            if p['round'] <= number) for r, _ in points])),
                        refitted_cases=sum(r.get('supplement_origin') == 'refitted_current_code'
                                           for r, _ in points))
            for j in range(3):
                item[f'coverage90_u{j+1}'] = float(covers[j])
                item[f'width90_u{j+1}'] = float(widths[j])
            result.append(item)
    return result


def write_tables(output, stages):
    standard = summarize(output)
    rows = [r for _, r in records(output, stages)]
    budget = budget_summary(rows)
    path = Path(output)/'budget_efficiency.csv'
    with path.open('w', newline='') as f:
        if budget:
            writer = csv.DictWriter(f, fieldnames=list(budget[0]))
            writer.writeheader()
            writer.writerows(budget)
    audit = dict(plan=build_plan(output, stages),
                 inherited_v2_seconds=sum(r.get('total_seconds', 0.) for r in rows
                                          if r.get('supplement_origin') == 'copied_v2'),
                 supplementary_density_seconds=sum(r.get('supplement_density_seconds', 0.) for r in rows),
                 recovered_job_seconds=sum(r.get('supplement_recovery_seconds', 0.) for r in rows),
                 note='Hybrid repair of v2: inherited fitting and supplemental work are separate. '
                 'Refits use current code; MCMC cases excluded from iid SBC. '
                 'Common NLL cases fixed across rounds within each method/seed/stage; '
                 'different methods may still have different common cases. '
                 'Source fitting and previous failed attempts are additional costs.',
                 completed_jobs=standard['completed_jobs'])
    atomic_json(Path(output)/'supplement_summary.json', audit)
    return audit


def input_inventory(source, stages):
    selected = {source/'manifest.json', source/'fw/source/source.pt'}
    for path, row in records(source, stages):
        selected.add(path)
        if row['status'] == 'completed':
            selected.add(path.parent/'samples.npy')
            for p in row.get('rounds', []):
                selected.add(path.parent/f"round_{p['round']}.pt")
    for directory in ('source', 'development', 'observations'):
        selected.update(p for p in (source/'fw'/directory).rglob('*')
                        if p.is_file() and p.suffix in ('.npz', '.json'))
    inventory = {}
    for p in sorted(selected):
        if not p.is_file():
            raise FileNotFoundError(f'Required original artifact missing: {p}')
        inventory[str(p.relative_to(source))] = file_hash(p)
    return inventory


def config_from_input(manifest, args):
    original = manifest['configuration']['training']
    allowed = {f.name for f in fields(TrainConfig)}-{'sampling'}
    values = {k: v for k, v in original.items() if k in allowed}
    for key in ('rounds', 'fw_source_rounds'):
        if key in values:
            values[key] = tuple(values[key])
    sampling = replace(SamplingConfig(), method=args.sampling,
                       rejection_max_draws=args.rejection_max)
    return TrainConfig(**{**values, 'norm_max': args.norm_max,
                         'norm_rse': args.norm_rse, 'sampling': sampling})


def repair_densities(source, output, stages, cfg, limit=None):
    jobs = [(p, r) for p, r in records(output, stages) if density_targets(r)]
    if limit is not None:
        jobs = jobs[:limit]
    failures = 0
    for index, (path, row) in enumerate(jobs, 1):
        obs, theta, x = observation_arrays(output, row['stage'], row['case'])
        for number in density_targets(row):
            print(f'[density {index}/{len(jobs)}] {path.parent.relative_to(output)} round={number}', flush=True)
            # Recovered jobs have new checkpoints; copied jobs use old weights.
            if row['method'] == 'source_only':
                checkpoint = Path(output)/'fw/source/source.pt'
            else:
                checkpoint_root = output if row.get('supplement_origin') == 'refitted_current_code' else source
                checkpoint = Path(checkpoint_root)/path.parent.relative_to(output)/f'round_{number}.pt'
            started = time.perf_counter()
            event = path.parent/f'supplement_density_round_{number}.json'
            try:
                net = restore_network(checkpoint, theta, x)
                y = torch.as_tensor(obs['y'][None], dtype=torch.float32)
                # Cache only fixed embedding, preserving all learned weights.
                with torch.no_grad():
                    cached = _fixed_context_net(net, y)
                seed = seed_for('fw', row['stage'], row['case'], row['seed'], f'supplement_density_{number}')
                density = score_density(cached, y, obs['theta'], cfg, seed)
                elapsed = time.perf_counter()-started
                row = with_density(row, number, density, elapsed)
                atomic_json(path, row)
                atomic_json(event, dict(status='completed', checkpoint=str(checkpoint),
                                       checkpoint_sha256=file_hash(checkpoint), seed=seed,
                                       seconds=elapsed, **density))
                if not density['normalization']['reliable']:
                    failures += 1
                print(f"  mass={density['normalization']['mass']:.6g} "
                      f"RSE={density['normalization']['relative_se']:.4g} "
                      f"reliable={density['normalization']['reliable']} seconds={elapsed:.1f}", flush=True)
            except Exception as exc:
                failures += 1
                atomic_json(event, dict(status='failed', error=str(exc),
                                       seconds=time.perf_counter()-started,
                                       traceback=traceback.format_exc()))
                print(traceback.format_exc(), file=sys.stderr, flush=True)
    return failures


def recover_jobs(output, stages, cfg, project, limit=None):
    jobs = [(p, r) for p, r in records(output, stages) if r['status'] != 'completed']
    if limit is not None:
        jobs = jobs[:limit]
    source = torch.load(Path(output)/'fw/source/source.pt', map_location='cpu', weights_only=True)['state']
    failures = 0
    for index, (path, row) in enumerate(jobs, 1):
        print(f'[recover {index}/{len(jobs)}] {path.parent.relative_to(output)}', flush=True)
        obs, theta, x = observation_arrays(output, row['stage'], row['case'])
        setting = 'control' if row['stage'] == 'controls' else 'shift'
        sim = Simulator('fw', setting, project)
        with np.load(Path(output)/'fw/development'/f'{setting}.npz', allow_pickle=False) as f:
            scale, active = f['scale'].copy(), f['active'].copy()
        started = time.perf_counter()
        ok = run_job(Path(output), 'fw', row['stage'], row['case'], row['seed'], row['method'],
                     source, obs, theta, x, sim, cfg, stage_info(row['stage'])[2], scale, active)
        recovered = json.loads(path.read_text())
        recovered['supplement_origin'] = ('reevaluated_source' if row['method'] == 'source_only'
                                           else 'refitted_current_code')
        recovered['supplement_input_result_sha256'] = row.get('supplement_input_result_sha256')
        recovered['supplement_recovery_seconds'] = row.get('supplement_recovery_seconds', 0.)+time.perf_counter()-started
        recovered['supplement_recovery_sampling'] = asdict(cfg.sampling)
        atomic_json(path, recovered)
        failures += (not ok or bool(density_targets(recovered)))
    return failures


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-root', type=Path, default=WORKSPACE/'outputs/fw-paper-target-v2')
    p.add_argument('--output-root', type=Path, default=WORKSPACE/'outputs/fw-paper-target-v2-supplement')
    p.add_argument('--project-root', type=Path, default=PROJECT)
    p.add_argument('--stages', nargs='+', choices=STAGES, default=list(STAGES))
    p.add_argument('--phase', choices=('all', 'density', 'recover', 'budget'), default='all')
    p.add_argument('--sampling', choices=('rejection', 'auto', 'mcmc'), default='rejection')
    p.add_argument('--rejection-max', type=int, default=80000000)
    p.add_argument('--norm-max', type=int, default=160000000)
    p.add_argument('--norm-rse', type=float, default=.01)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--limit', type=int, help='Debug: process at most this many jobs per phase; resume without limit')
    p.add_argument('--dry-run', action='store_true', help='Print plan without writing files, fitting or evaluating')
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    source, output = args.input_root.resolve(), args.output_root.resolve()
    validate_roots(source, output)
    if args.threads < 1 or args.norm_max < 10000 or args.rejection_max < 1 or not 0 < args.norm_rse <= .01:
        raise ValueError('Positive budgets/threads required; normalization RSE must be <= original 1%')
    if args.limit is not None and args.limit < 1:
        raise ValueError('--limit must be positive')
    if len(set(args.stages)) != len(args.stages):
        raise ValueError('Repeated stages are not allowed')
    original = json.loads((source/'manifest.json').read_text())
    if original['configuration']['version'] != 'lf-abm-2026-10-01-fw-paper-target-v2':
        raise ValueError('This supplement requires the FW v2 protocol')
    cfg = config_from_input(original, args)
    plan = build_plan(source, args.stages)
    if not plan['jobs'] or plan['running_input_jobs']:
        raise ValueError('Input must contain finished jobs; do not supplement an active run')
    print(json.dumps(dict(input_root=str(source), output_root=str(output),
                          phase=args.phase, original_plan=plan, limit=args.limit,
                          training=asdict(cfg)), indent=2), flush=True)
    if args.dry_run:
        return 0
    torch.set_num_threads(args.threads)
    activate_project(args.project_root)
    # Source is locked as well, preventing a cooperating runner from changing it
    # during snapshot/evaluation. Do not create any files in the original root.
    with (source/'run.lock').open('r') as input_lock:
        try:
            fcntl.flock(input_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Original experiment is still locked by a running process')
        output.mkdir(parents=True, exist_ok=True)
        with (output/'run.lock').open('a+') as output_lock:
            try:
                fcntl.flock(output_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError('Another supplement process is writing this output')
            code_paths = list(Path(__file__).parent.glob('*.py')) + [WORKSPACE/'gradspace_v2.py']
            code_paths += list((args.project_root/'sbi4abm1'/'sbi').rglob('*.py'))
            code_paths += [args.project_root/'sbi4abm1/models/FrankeWesterhoff.py']
            ensure_manifest(output, dict(version='fw-v2-supplement-2026-10-05',
                input_root=str(source), input_hashes=input_inventory(source, args.stages),
                stages=args.stages, training=json.loads(json.dumps(asdict(cfg))),
                threads=args.threads, project_root=str(args.project_root.resolve()),
                code_hashes={str(p): file_hash(p) for p in code_paths}))
            import_artifacts(source, output, args.stages)
            failures = 0
            try:
                if args.phase in ('all', 'density'):
                    failures += repair_densities(source, output, args.stages, cfg, args.limit)
                if args.phase in ('all', 'recover'):
                    failures += recover_jobs(output, args.stages, cfg, args.project_root, args.limit)
            finally:
                audit = write_tables(output, args.stages)
            print(json.dumps(audit, indent=2), flush=True)
            print(f'Finished phase={args.phase}; failures/unreliable evaluations={failures}. '
                  f'Results: {output}', flush=True)
            return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
