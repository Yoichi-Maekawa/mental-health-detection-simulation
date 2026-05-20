"""
run_analysis.py
===============
Top-level script that reproduces Tables 3–5 of the paper.

Usage
-----
    python run_analysis.py [--n N] [--seed SEED] [--model {primary,phq9,both}]

Outputs
-------
    results_primary.csv        — Table 3 (primary model, all 6 detection models)
    results_phq9.csv           — Table 5 (PHQ-9 sensitivity analysis)
    results_v5_twolayer.csv    — Two-layer baseline comparison (v4 vs v5)
    results_noise.csv          — Noise statistics by industry
"""
import argparse
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

from config import (
    N, SEED, INDUSTRY_PARAMS,
    STRESS_CHECK_DAY, MONTHLY_DAYS, WEEKLY_DAYS,
    CL1_SFD, CL1_CT, CL2_CONSEC,
    STEP_RATIO_PRIMARY, INACT_PROB_PRIMARY,
    STEP_RATIO_PHQ9, INACT_PROB_PHQ9,
)
from simulation_framework.synthetic_population import gen_cohort
from simulation_framework.feature_extraction import feats_v4, feats_v5
from simulation_framework.group_norms import build_group_norms
from simulation_framework.detection_models import run_ma, run_mb, run_mc, run_mc_v5
from simulation_framework.evaluation import calc


def run_industry(industry: str, p: dict, n: int, seed: int,
                 step_ratio, inact_prob, run_v5: bool = False):
    """Run all detection models for one industry; return list of result dicts."""
    results = []
    noise_rows = []

    df, dfp = gen_cohort(p, n, seed, step_ratio=step_ratio, inact_prob=inact_prob)
    n_onset = int(dfp.ho.sum())

    # Group norms for two-layer baseline (v5)
    group_norm = build_group_norms(df)

    # Noise statistics
    healthy = df[df.ph == 'normal']
    noise_rows.append({
        'industry':                   industry,
        'noise_inact_rate_pct':       round(healthy['noise'].mean() * 100, 1),
        'cluster_rate_pct':           round(healthy['cluster'].mean() * 100, 1),
        'step_reduction_noise_pct':   round(
            (1 - healthy[healthy['noise']]['ts'].mean() /
             max(1, healthy[~healthy['noise']]['ts'].mean())) * 100, 1),
        'group_norm_median':          round(group_norm['median'], 0),
    })

    # Features
    dff_v4 = feats_v4(df)

    # Models A and B
    for label, m in [
        ('A1:Annual',       calc(run_ma(df, dfp, p['sc_s'], p['sc_p'], [STRESS_CHECK_DAY]), n_onset)),
        ('A2:Monthly',      calc(run_ma(df, dfp, p['sc_s'], p['sc_p'], MONTHLY_DAYS), n_onset)),
        ('A3:Weekly',       calc(run_ma(df, dfp, p['sc_s'], p['sc_p'], WEEKLY_DAYS), n_onset)),
        ('B:Inaction-only', calc(run_mb(df, dfp), n_onset)),
    ]:
        results.append({'industry': industry, 'model': label, 'n_onset': n_onset, 'n': n, **m})

    # Model C — v4 (personal baseline only)
    c_v4 = run_mc(dff_v4, dfp, sfd=CL1_SFD, ct=CL1_CT, ci=CL2_CONSEC)
    for level in (1, 2):
        results.append({'industry': industry, 'model': f'C-L{level}b[v4]',
                        'n_onset': n_onset, 'n': n, **calc(c_v4, n_onset, level)})

    # Model C — v5 (two-layer baseline)
    if run_v5:
        dff_v5 = feats_v5(df, group_norm)
        c_v5 = run_mc_v5(dff_v5, dfp, sfd=CL1_SFD, ct=CL1_CT, ci=CL2_CONSEC)
        for level in (1, 2):
            results.append({'industry': industry, 'model': f'C-L{level}b[v5]',
                            'n_onset': n_onset, 'n': n, **calc(c_v5, n_onset, level)})

    return results, noise_rows


def main(n: int, seed: int, model: str):
    t0 = time.time()
    all_results = []
    all_noise   = []

    print(f'Phase 0 in silico simulation | n={n:,}/industry | seed={seed}')
    print(f'Model configuration: {model}\n')

    # Primary model (Table 3)
    if model in ('primary', 'both'):
        print('=== Primary model (Custom phase model) ===')
        for ind, p in INDUSTRY_PARAMS.items():
            print(f'  [{ind}]', end=' ', flush=True)
            res, noise = run_industry(
                ind, p, n, seed,
                step_ratio=STEP_RATIO_PRIMARY,
                inact_prob=INACT_PROB_PRIMARY,
                run_v5=(model == 'both'),
            )
            for r in res:
                r['population_model'] = 'primary'
            all_results.extend(res)
            all_noise.extend(noise)
            print(f'done ({time.time()-t0:.0f}s)')

    # PHQ-9 sensitivity analysis (Table 5)
    if model in ('phq9', 'both'):
        print('\n=== PHQ-9 severity model (sensitivity analysis) ===')
        n_phq9 = min(n, 1000)   # reduced N as in paper
        for ind, p in INDUSTRY_PARAMS.items():
            print(f'  [{ind}]', end=' ', flush=True)
            res, _ = run_industry(
                ind, p, n_phq9, seed,
                step_ratio=STEP_RATIO_PHQ9,
                inact_prob=INACT_PROB_PHQ9,
                run_v5=False,
            )
            for r in res:
                r['population_model'] = 'phq9'
            all_results.extend(res)
            print(f'done ({time.time()-t0:.0f}s)')

    rdf   = pd.DataFrame(all_results)
    noise = pd.DataFrame(all_noise)

    # Save
    primary = rdf[rdf.population_model == 'primary']
    primary.to_csv('results_primary.csv', index=False, encoding='utf-8-sig')
    print('\nSaved: results_primary.csv')

    if model in ('phq9', 'both'):
        phq9 = rdf[rdf.population_model == 'phq9']
        phq9.to_csv('results_phq9.csv', index=False, encoding='utf-8-sig')
        print('Saved: results_phq9.csv')

    if model == 'both':
        v5 = primary[primary.model.str.contains('v5|v4', na=False)]
        v5.to_csv('results_v5_twolayer.csv', index=False, encoding='utf-8-sig')
        print('Saved: results_v5_twolayer.csv')

    noise.to_csv('results_noise.csv', index=False, encoding='utf-8-sig')
    print('Saved: results_noise.csv')

    print(f'\nTotal runtime: {time.time()-t0:.0f}s')

    # Summary table
    avg = primary.groupby('model')[['s', 'pv', 'f', 'na']].mean()
    avg.columns = ['Sensitivity', 'PPV', 'F1', 'Alerts/10k/yr']
    avg[['Sensitivity', 'PPV', 'F1']] *= 100
    print('\n=== 4-industry average (primary model) ===')
    print(avg.round(1).to_string())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--n',     type=int, default=N,
                        help=f'Workers per industry (default: {N})')
    parser.add_argument('--seed',  type=int, default=SEED,
                        help=f'Random seed (default: {SEED})')
    parser.add_argument('--model', choices=['primary', 'phq9', 'both'],
                        default='primary',
                        help='Which population model to run (default: primary)')
    args = parser.parse_args()
    main(args.n, args.seed, args.model)
