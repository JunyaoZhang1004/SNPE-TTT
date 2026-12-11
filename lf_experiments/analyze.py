"""Tables and paired contrasts; repeated training seeds remain separate."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon


def finite(value):
    return value is not None and np.isfinite(value)


def summarize(root):
    root=Path(root);records=[];failures=[]
    for path in root.glob('*/*/case_*/seed_*/*/result.json'):
        row=json.loads(path.read_text())
        if row.get('status')=='completed': records.append(row)
        else: failures.append({'path':str(path),**row})
    groups=defaultdict(list)
    for row in records: groups[(row['model'],row['stage'],row['seed'],row['method'])].append(row)
    aggregates=[];rank_tables=[]
    for (model,stage,seed,method),rows in sorted(groups.items()):
        reliable=[r for r in rows if r['normalization']['reliable'] and finite(r['nll'])]
        scores=[r['energy_score'] for r in rows if finite(r.get('energy_score'))]
        row={'model':model,'stage':stage,'seed':seed,'method':method,'cases':len(rows),
             'reliable_nll_cases':len(reliable),'unreliable_nll_cases':len(rows)-len(reliable),
             'mean_nll':float(np.mean([r['nll'] for r in reliable])) if reliable else None,
             'predictive_score_cases':len(scores),'mean_energy_score':float(np.mean(scores)) if scores else None,
             'mean_seconds':float(np.mean([r['total_seconds'] for r in rows])),
             'prior_nll_reference':0.}
        for level in ('50','80','90','95'):
            available=[r for r in rows if level in r['metrics']['coverage']]
            if available:
                cover=np.mean([r['metrics']['coverage'][level] for r in available],axis=0)
                width=np.mean([r['metrics']['width'][level] for r in available],axis=0)
                for p in range(3): row[f'coverage_{level}_u{p+1}']=float(cover[p]);row[f'width_{level}_u{p+1}']=float(width[p])
        aggregates.append(row)
        sbc_rows=[r for r in rows if r['metrics'].get('sbc_valid',True)
                  and r['metrics'].get('rank_bins') is not None]
        row['iid_sbc_cases']=len(sbc_rows)
        row['excluded_correlated_sbc_cases']=len(rows)-len(sbc_rows)
        bins=np.asarray([r['metrics']['rank_bins'] for r in sbc_rows])
        for projection in range(6) if sbc_rows else ():
            counts=np.bincount(bins[:,projection],minlength=10)
            rank_tables.append({'model':model,'stage':stage,'seed':seed,'method':method,
                'projection':projection,'cases':len(sbc_rows),**{f'bin_{i}':int(counts[i]) for i in range(10)}})
    # Prespecified primary family: five contrasts x two models, formal seed123.
    contrasts=[]
    for model in ('fw','hopfield'):
        bymethod=defaultdict(dict)
        for r in records:
            if r['model']==model and r['stage']=='formal' and (r['seed']==123 or r['method']=='source_only'):
                bymethod[r['method']][r['case']]=r
        for a,b in [('full','source_only'),('full','scratch'),('lora','full'),('grad_fpa','full'),('grad_pea','full')]:
            shared=sorted(set(bymethod[a])&set(bymethod[b]))
            valid=[i for i in shared if all(bymethod[m][i]['normalization']['reliable'] and finite(bymethod[m][i]['nll']) for m in (a,b))]
            delta=np.array([bymethod[a][i]['nll']-bymethod[b][i]['nll'] for i in valid])
            item={'model':model,'contrast':f'{a}_minus_{b}','paired_cases':len(valid),
                  'available_pairs':len(shared),'excluded_unreliable_pairs':len(shared)-len(valid),
                  'negative_favors':a,'expected_formal_cases':100}
            if len(delta):
                rng=np.random.default_rng(9311)
                boot=np.mean(delta[rng.integers(0,len(delta),(10000,len(delta)))],axis=1)
                ci=np.quantile(boot,[.025,.975])
                p=1. if np.all(delta==0) else float(wilcoxon(delta,alternative='two-sided').pvalue)
                item.update({'mean_delta':float(delta.mean()),'pointwise_ci_low':float(ci[0]),'pointwise_ci_high':float(ci[1]),
                    'wilcoxon_p':p,'interpretation':'pointwise mean bootstrap CI; Wilcoxon is a separate signed-rank hypothesis',
                    'complete':len(shared)==100 and len(valid)==100})
            contrasts.append(item)
    tested=sorted([c for c in contrasts if 'wilcoxon_p' in c],key=lambda c:c['wilcoxon_p'])
    previous=0.
    for index,c in enumerate(tested):
        previous=max(previous,min(1.,(10-index)*c['wilcoxon_p']))
        c['holm_p_family10']=previous
    summary={'groups':aggregates,'primary_contrasts':contrasts,'incomplete_or_failed':failures,
             'completed_jobs':len(records),'failed_or_running_jobs':len(failures),
             'calibration_note':'Only formal/controls unique observations count as independent calibration. Pilot/repeats seeds are reported separately. Correlated MCMC draws are excluded from iid SBC ranks; inspect exclusion rates because eligible cases are selected by sampler efficiency.',
             'mcmc_note':'MCMC diagnostics assess mixing, not posterior accuracy. Central intervals and predictive scores from correlated draws have Monte Carlo error; the off-diagonal predictive energy score is only approximately unbiased for these cases.',
             'nll_note':'Unreliable support normalizations are explicitly counted and excluded from numerical comparisons; inspect failure rates.',
             'inference_note':'No claim of exact posterior accuracy; no reference posterior or likelihood evaluations.'}
    summary['previous_failed_or_interrupted_attempts']=[{'path':str(p),**json.loads(p.read_text())}
        for p in root.glob('*/*/case_*/seed_*/*/attempt_*.json')]
    from .run import atomic_json
    atomic_json(root/'summary.json',summary)
    for filename,table in [('summary.csv',aggregates),('sbc_rank_bins.csv',rank_tables),('paired_nll.csv',contrasts)]:
        keys=list(dict.fromkeys(k for row in table for k in row))
        with (root/filename).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(table)
    # Flatten the per-observation final metrics for manuscript analysis.
    table=[]
    for r in records:
        table.append({k:r.get(k) for k in ('model','stage','case','seed','method','nll','energy_score','total_seconds','trainable_parameters','simulation_budget')}
                     | {'normalization_reliable':r['normalization']['reliable'],
                        'sampling_method':r.get('sampling',{}).get('method','rejection'),
                        'sbc_valid':r['metrics'].get('sbc_valid',True)})
    keys=list(dict.fromkeys(k for row in table for k in row))
    with (root/'per_observation.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(table)
    budget=[]
    for r in records:
        for point in r.get('intermediate',[]):
            density=point.get('density') or {}
            budget.append({k:r[k] for k in ('model','stage','case','seed','method')} | {
                'round':point['round'],'simulations':point['cumulative_simulations'],
                'nll':density.get('nll'),'normalization_reliable':density.get('normalization',{}).get('reliable',False)})
    keys=list(dict.fromkeys(k for row in budget for k in row))
    with (root/'budget_curve.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(budget)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('output_root',type=Path)
    print(json.dumps(summarize(parser.parse_args().output_root),indent=2))
