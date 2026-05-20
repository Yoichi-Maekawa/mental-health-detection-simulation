"""
config.py — Simulation parameters for Phase 0 in silico study.

All values correspond directly to Table 1 and Table 2 of the paper.
Edit here to reproduce sensitivity analyses or scenario variants.
"""

# ── Execution parameters ──────────────────────────────────────────────────────
N    = 10_000   # workers per industry
SEED = 42       # fixed random seed for reproducibility

# ── Industry-specific cohort parameters (Table 1) ────────────────────────────
# onset : annual incidence rate
# sc_s  : stress-check sensitivity (annual check TP rate)
# sc_p  : stress-check PPV
# sm    : mean work-hours step count (normal phase)
# ss    : SD of step count across workers
# cv    : within-person coefficient of variation (daily variability)
# rr    : proportion of remote/low-step workers
# rs    : step-count ratio for remote workers relative to sm

INDUSTRY_PARAMS = {
    'IT': {
        'onset': 0.05, 'sc_s': 0.06, 'sc_p': 0.08,
        'sm': 5500, 'ss': 1200, 'cv': 0.15, 'rr': 0.45, 'rs': 0.55,
    },
    'Healthcare': {
        'onset': 0.08, 'sc_s': 0.08, 'sc_p': 0.12,
        'sm': 8500, 'ss': 1800, 'cv': 0.18, 'rr': 0.05, 'rs': 0.55,
    },
    'Finance': {
        'onset': 0.06, 'sc_s': 0.07, 'sc_p': 0.10,
        'sm': 6000, 'ss': 1300, 'cv': 0.14, 'rr': 0.30, 'rs': 0.55,
    },
    'Care': {
        'onset': 0.10, 'sc_s': 0.05, 'sc_p': 0.08,
        'sm': 9500, 'ss': 2000, 'cv': 0.20, 'rr': 0.02, 'rs': 0.55,
    },
}

# ── Mental health trajectory model (Table 2) ─────────────────────────────────
# Six sequential health phases.
# STEP_RATIO  : work-hours step count relative to individual normal-phase baseline.
# INACT_PROB  : daily probability of missing both work-start and work-end clicks.

PHASES = ['normal', 'early', 'prodromal', 'active', 'severe', 'recovery']

# Primary model (Custom phase model, Model A)
STEP_RATIO_PRIMARY  = [1.00, 0.78, 0.60, 0.42, 0.25, 0.65]
INACT_PROB_PRIMARY  = [0.03, 0.05, 0.12, 0.55, 0.85, 0.08]

# PHQ-9 severity-calibrated model (Model B — sensitivity analysis)
STEP_RATIO_PHQ9     = [1.00, 0.88, 0.72, 0.55, 0.38, 0.75]
INACT_PROB_PHQ9     = [0.03, 0.07, 0.20, 0.45, 0.70, 0.08]

# Onset window: cases drawn uniformly from day 30 to day 305
ONSET_DAY_MIN = 30
ONSET_DAY_MAX = 305

# Active phase duration (days): Normal(mean, sd), minimum enforced
ACTIVE_DURATION_MEAN = 30
ACTIVE_DURATION_SD   = 10
ACTIVE_DURATION_MIN  = 7

# ── Noise parameters (Section 2.4) ───────────────────────────────────────────
NOISE_BIZ    = 0.05   # business travel: daily probability
NOISE_DEVICE = 0.02   # device failure: daily probability
NOISE_APP    = 0.03   # app fatigue / notification suppression
NOISE_WFH    = 0.04   # sudden shift to remote work

# Consecutive inaction clusters (short absences/holidays)
CLUSTER_PER_YEAR_MIN = 1
CLUSTER_PER_YEAR_MAX = 2
CLUSTER_LENGTH_MIN   = 2   # days
CLUSTER_LENGTH_MAX   = 4   # days

# Busy seasons: 2 per year, each lasting 14–28 days
N_BUSY_SEASONS    = 2
BUSY_DURATION_MIN = 14
BUSY_DURATION_MAX = 28
BUSY_AFFECT_PROB  = 0.40   # fraction of busy-period days actually affected

# ── Algorithm parameters (Section 2.6) ───────────────────────────────────────
STRESS_CHECK_DAY = 334          # fixed annual check day (late November)
MONTHLY_DAYS     = list(range(30, 365, 30))
WEEKLY_DAYS      = list(range(7,  365, 7))

# C-L1b: step-decline early alert (recommended threshold)
CL1_SFD = 7     # consecutive days with step-decline flag required
CL1_CT  = 0.45  # composite score threshold (alternative trigger)

# C-L2b: two-stage confirmed alert
CL2_CONSEC = 5  # consecutive inaction days after L1 required for L2

# Composite risk score weights
COMP_W_DECLINE = 0.40
COMP_W_SLOPE   = 0.20
COMP_W_END_SD  = 0.20
COMP_W_START   = 0.20

# Feature extraction windows
B28_WINDOW     = 28   # personal baseline rolling window (days)
B28_MIN_OBS    = 10   # minimum valid observations for b28 to be reliable
MA7_WINDOW     = 7
MA7_MIN_OBS    = 3
MA14_WINDOW    = 14
MA14_MIN_OBS   = 5

# Step-decline thresholds
DECLINE_THRESH_7D  = 0.20   # 20% decline on 7-day MA triggers sf7
DECLINE_THRESH_14D = 0.15   # 15% decline on 14-day MA triggers sf14
SLOPE_THRESH       = -300   # 7-day difference slope (steps) triggers sflag

# ── Two-layer baseline (v5, Section 2.5.1) ───────────────────────────────────
GROUP_NORM_THRESH = 0.65   # steps < 65% of group median triggers sf_group
