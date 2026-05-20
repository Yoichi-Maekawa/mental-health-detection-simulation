# Occupational Mental Health Detection — Phase 0 In Silico Simulation Framework

This repository contains a research simulation framework for an in silico design
study of occupational mental health deterioration detection using inaction
signals and preceding step-count decline.

## Structure

```text
simulation_framework/
├── synthetic_population.py
├── feature_extraction.py
├── detection_models.py
├── evaluation.py
└── group_norms.py

run_analysis.py
config.py
requirements.txt
notebooks/
├── cell3_function_defs.py
├── cell4_main_execution.py
└── cell5_results_display.py
```

## Requirements

```bash
pip install -r requirements.txt
```

## Quickstart

Use a small `--n` first to verify the environment:

```bash
python run_analysis.py --n 10 --model primary
python run_analysis.py --n 10 --model both
```

Full simulation:

```bash
python run_analysis.py
```

Outputs:

- `results_primary.csv`
- `results_phq9.csv` when `--model phq9` or `--model both`
- `results_v5_twolayer.csv` when `--model both`
- `results_noise.csv`

## Design Rationale for Threshold Selection

The recommended C-L1b parameters (`sfd=7`, `ct=0.45`) were chosen to
prioritize early-alert coverage and lead time, not to maximize F1. In an
internal threshold sensitivity audit, stricter thresholds such as `sfd=8` and
`ct=0.50` yielded higher PPV and F1, but reduced the early-alert lead time.
This trade-off is intentional: L1 is designed as a high-sensitivity
self-notification layer, whereas L2 is the higher-precision confirmed alert.

The `sdiff7` feature uses `shift(1).diff(7)`, which computes the 7-day
difference using observations up to the previous day. This follows the
study-wide convention that same-day observations are excluded from baseline and
trend features. Removing the shift can increase PPV/F1 in this simulation, but
shortens lead time; the current implementation therefore prioritizes early
capture rather than post hoc F1 maximization.

The two-layer baseline (`v5`) is included as an exploratory extension for the
period before a reliable 28-day personal baseline is available. The primary
paper results use the personal-baseline configuration (`v4`) unless otherwise
specified.

## License

MIT License. See `LICENSE`.
