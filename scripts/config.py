"""Single source of every setting, model input and outcome for the PTB-XL project.

Purpose : holds all paths, folds, exclusion rules, outcomes, feature lists,
          subgroup definitions and analysis settings. Other scripts import
          from here and define no settings of their own.
Inputs  : the 12SL features file, header row only (to build FEATURES and check names).
Outputs : none. This module writes nothing.
"""
import csv
from pathlib import Path

# ---------------------------------------------------------------- 1. File locations
# Project root: one level above scripts/.
ROOT = Path(__file__).resolve().parents[1]
# Paths written into .txt notes
# Notes name their inputs by their place in the repository (for example data/cleaned/run2.csv), never
# by the absolute path on the machine that ran them. The audit found the Windows user name and the
# OneDrive folder in the notes of scripts 01 and 03 to 12 (audit_public_2026-12-03.txt, 10.4). The
# path inside the repository is kept rather than the bare file name, because file names repeat across
# folders (five fold10_predictions.csv) and the folder is what shows, for example, that 12SL features
# were read from features/ and not features/old/ (Pauleen, 2026-12-03). Scripts 13 onwards already
# wrote paths this way.
def repo_path(path):
    """A path as it appears inside the repository, with forward slashes. A path outside the
    repository (for example a Python interpreter installed elsewhere) is shown by its file name only."""
    path = Path(path)
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.name

RAW_DIR = ROOT / "data" / "raw"
# Raw PTB-XL 1.0.3 folder (read only).
PTBXL_DIR = (RAW_DIR / "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
             / "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3")
DATABASE_CSV = PTBXL_DIR / "ptbxl_database.csv"
SCP_STATEMENTS_CSV = PTBXL_DIR / "scp_statements.csv"
PTBXL_SHA256SUMS = PTBXL_DIR / "SHA256SUMS.txt"
# 12SL feature dataset 1.0.1 folder (read only). Use features\, never features\old\.
FEATURE_ROOT = (RAW_DIR / "ptb-xl-a-comprehensive-electrocardiographic-feature-dataset-1.0.1"
                / "ptb-xl-a-comprehensive-electrocardiographic-feature-dataset-1.0.1")
FEATURES_12SL_CSV = FEATURE_ROOT / "features" / "12sl_features.csv"
FEATURES_SHA256SUMS = FEATURE_ROOT / "SHA256SUMS.txt"
# Processed outputs go here.
OUTPUT_DIR = ROOT / "data" / "cleaned"
# Layer 3 case viewer app (section 20). Defined here with the other folders because section 21
# checks the LVH folders against it and is read before section 20.
APP_DIR = ROOT / "app"

# Column names used across the PTB-XL tables.
ID_COLUMN = "ecg_id"            # record id, in all three tables
PATIENT_COLUMN = "patient_id"   # patient id in ptbxl_database.csv
FOLD_COLUMN = "strat_fold"      # stratified fold, 1 to 10
SEX_COLUMN = "sex"
AGE_COLUMN = "age"
PACEMAKER_COLUMN = "pacemaker"  # non-empty = pacemaker ECG
FILENAME_COLUMN = "filename_lr" # 100 Hz record path stem

# ---------------------------------------------------------------- 2. Folds
# Fixed by the PTB-XL authors so results are comparable with published work.
ALL_FOLDS = list(range(1, 11))   # all ten folds, 1 to 10
TRAIN_FOLDS = list(range(1, 9))  # folds 1 to 8 for training
VALIDATION_FOLD = 9              # fold 9 for model selection
TEST_FOLD = 10                   # fold 10 held out for final results

# ---------------------------------------------------------------- 3. Exclusions
# Run 1 (sanity check, replicates Strodthoff et al. 2021):
#   exclude only records with no diagnostic superclass. Ages and pacemaker ECGs kept.
RUN1_EXCLUDE_NO_SUPERCLASS = True

# Run 2 (main analysis): Run 1 exclusions, plus the rules below, applied in this order.
RUN2_EXCLUDE_PACEMAKER = True    # paced rhythms make QRS and ST morphology uninterpretable
MIN_AGE = 18                     # pediatric ECGs differ from adults' (Mayourian et al., Circulation 2024)
AXIS_COLUMNS = ["R_AxisFrontal_Global", "T_AxisFront_Global"]  # kept as features
# Run 2 also excludes ECGs with an empty value in either AXIS_COLUMNS column:
# an empty axis value cannot be used as a model input.

# PTB-XL stores ages over 89 as the code 300. Recode it to 90 in Run 2 only.
AGE_300_CODE = 300
AGE_300_RECODE = 90

# ---------------------------------------------------------------- 4. Outcomes
# Five diagnostic superclasses, built as in Wagner et al. 2020 Fig 7:
# a record is positive for a superclass if any of its scp_codes maps to it
# and that statement has diagnostic == 1 in scp_statements.csv.
# The likelihood value is ignored.
DIAGNOSTIC_FLAG = 1.0   # value of the 'diagnostic' column that counts as a diagnostic statement
OUTCOMES = ["NORM", "MI", "STTC", "CD", "HYP"]

# ---------------------------------------------------------------- 5. Features
# Written out by name because each is a modelling decision.
# Baseline features: the four measures used in the baseline model.
BASELINE_FEATURES = [
    "HR__Global",              # heart rate
    "QRS_Dur_Global",          # QRS duration
    "QT_IntBazett_Global",     # QT interval, Bazett-corrected
    "R_AxisFrontal_Global",    # frontal R-wave axis
]

# Dropped: P-wave and atrial measures are empty when no P wave is detected,
# which is mostly atrial fibrillation, so they cannot be used for every ECG.
DROPPED = [
    "P_Dur_Global",
    "P_Off_Global",
    "P_On_Global",
    "PR_Int_Global",
    "P_AxisFront_Global",
    "HR_Atrial_Global",
]
DROP_REASON = ("P-wave and atrial measurements are empty when no P wave is detected "
               "(mostly atrial fibrillation)")

# Expected counts. Each is checked below against the lists above or the 12SL file.
TOTAL_12SL_COLUMNS = 782  # 12SL feature columns, excluding ecg_id
N_FEATURES = 776          # model inputs: TOTAL_12SL_COLUMNS minus N_DROPPED
N_DROPPED = 6             # length of DROPPED
N_BASELINE = 4            # length of BASELINE_FEATURES

if len(DROPPED) != N_DROPPED:
    raise ValueError(f"config.py: DROPPED has {len(DROPPED)} names, expected {N_DROPPED}")
if len(BASELINE_FEATURES) != N_BASELINE:
    raise ValueError(f"config.py: BASELINE_FEATURES has {len(BASELINE_FEATURES)} names, expected {N_BASELINE}")

# Names checked against the 12SL file, then the feature list is built from it.
_REQUIRED_NAMES = [ID_COLUMN] + BASELINE_FEATURES + DROPPED + AXIS_COLUMNS


def _read_header(path):
    # Reads only the first row of a CSV, so the 93 MB file is not loaded here.
    with open(path, newline="", encoding="utf-8") as f:
        return next(csv.reader(f))


ALL_12SL_COLUMNS = _read_header(FEATURES_12SL_CSV)

# Stop with an error naming any written-out name that is not in the 12SL file.
_missing = [name for name in _REQUIRED_NAMES if name not in ALL_12SL_COLUMNS]
if _missing:
    raise ValueError(f"config.py: names not found in 12sl_features.csv: {_missing}")

if len(ALL_12SL_COLUMNS) - 1 != TOTAL_12SL_COLUMNS:  # -1 for ecg_id
    raise ValueError(f"config.py: 12SL file has {len(ALL_12SL_COLUMNS) - 1} columns excluding ecg_id, "
                     f"expected {TOTAL_12SL_COLUMNS}")

# All 12SL columns minus ecg_id and the dropped columns: the model inputs.
FEATURES = [c for c in ALL_12SL_COLUMNS if c not in set([ID_COLUMN] + DROPPED)]

# Stop if the feature list is not exactly N_FEATURES names.
if len(FEATURES) != N_FEATURES:
    raise ValueError(f"config.py: FEATURES has {len(FEATURES)} names, expected {N_FEATURES}")

# Duplicates: 12SL columns that are exact copies of another column on every row of run2.csv.
# Each pair is (dropped, kept). Kept names match BASELINE_FEATURES or are the standard clinical names.
DUPLICATES = [
    ("HR_Ventr_Global", "HR__Global"),             # heart rate; kept name is in BASELINE_FEATURES
    ("QT_IntCorr_Global", "QT_IntBazett_Global"),  # corrected QT; kept name is in BASELINE_FEATURES
    ("Q_On_Global", "QRS_On_Global"),              # QRS onset; kept name is the standard clinical name
    ("Q_Off_Global", "QRS_Off_Global"),            # QRS offset; kept name is the standard clinical name
]
DUPLICATE_REASON = ("Exact copy of another 12SL column on every row of run2.csv. "
                    "Removed from XGBoost onward so importance and SHAP values are not split between two names. "
                    "The LASSO kept both copies; with exact duplicates its coefficients are not unique "
                    "but its predictions are (Tibshirani, Electron J Stat 2013).")
N_FEATURES_DISTINCT = 772  # model inputs from XGBoost onward: N_FEATURES minus one name per DUPLICATES pair

# Stop with an error naming any dropped or kept name that is not in FEATURES.
_dup_missing = [name for pair in DUPLICATES for name in pair if name not in FEATURES]
if _dup_missing:
    raise ValueError(f"config.py: DUPLICATES names not found in FEATURES: {_dup_missing}")

# FEATURES minus the dropped copy of each pair, same order as FEATURES. FEATURES stays as the LASSO used it.
_dup_dropped = {dropped for dropped, _ in DUPLICATES}
FEATURES_DISTINCT = [c for c in FEATURES if c not in _dup_dropped]

# Stop if a kept name is missing from FEATURES_DISTINCT.
_kept_missing = [kept for _, kept in DUPLICATES if kept not in FEATURES_DISTINCT]
if _kept_missing:
    raise ValueError(f"config.py: DUPLICATES kept names missing from FEATURES_DISTINCT: {_kept_missing}")

# Stop if the distinct feature list is not exactly N_FEATURES_DISTINCT names.
if len(FEATURES_DISTINCT) != N_FEATURES_DISTINCT:
    raise ValueError(f"config.py: FEATURES_DISTINCT has {len(FEATURES_DISTINCT)} names, "
                     f"expected {N_FEATURES_DISTINCT}")

# ---------------------------------------------------------------- 6. Subgroups
# Sex coding as in Wagner et al. 2020, Table 2, General Metadata, p6.
SEX_CODING = {0: "male", 1: "female"}

# Age bands by upper bound (inclusive). Ages are integers after the Run 2 recode.
# Lower bound of the first band is MIN_AGE, so the bands cover 18 and above.
AGE_BANDS = [
    ("18 to 39", 39),
    ("40 to 60", 60),   # 60 included
    ("61 to 75", 75),
    ("over 75", None),  # no upper bound
]

# ---------------------------------------------------------------- 7. Analysis settings
SEED = 50                   # random seed for all sampling and model initialisation
BOOTSTRAP_ITERATIONS = 10000  # resamples for confidence intervals

# ---------------------------------------------------------------- 8. Noise fields
# Descriptive only: an ECG is never excluded for noise.
NOISE_FIELDS = ["static_noise", "burst_noise", "baseline_drift", "electrodes_problems"]

# ---------------------------------------------------------------- 9. CNN (Run 1 sanity check)
# fcn_wang replication (Strodthoff et al. 2021). Values come from the authors' code
# (github.com/helme/ecg_ptbxl_benchmarking) unless labelled otherwise. Source file and line are given.

# Input signal
CNN_LEADS = 12                      # 12-lead records (Strodthoff et al. 2021, p. 1520)
CNN_SAMPLING_RATE_HZ = 100          # 100 Hz records, the filename_lr (*_lr) files (Strodthoff et al. 2021, p. 1520)
WINDOW_SAMPLES = 250                # 2.5 s at 100 Hz (Strodthoff et al. 2021, p. 1521)
WINDOW_STRIDE = 125                 # half a window, for validation and test windows (authors' code, chunkify_valid=True)

# Normalisation
# One mean and one SD over all values of all training-fold signals, flattened (authors' code, utils.py l.316).
SCALER_FIT_FOLDS = TRAIN_FOLDS

# Architecture: fcn_wang
CONV_FILTERS = (128, 256, 128)      # 3 Conv1d layers (authors' code, basic_conv1d.py l.155)
CONV_KERNELS = (8, 5, 3)            # kernel sizes (authors' code, basic_conv1d.py l.155)
CONV_STRIDE = 1                     # stride 1 (authors' code, basic_conv1d.py l.13, _conv1d)
CONV_BIAS = False                   # no bias (authors' code, basic_conv1d.py l.13, _conv1d)
# Padding is (kernel - 1) // 2 for each layer (authors' code, basic_conv1d.py l.13, _conv1d).
# Each conv layer is followed by BatchNorm1d then ReLU (authors' code, basic_conv1d.py l.155).
# Weight initialisation: PyTorch defaults. The authors re-initialise with Kaiming-normal weights and
# zero biases (basic_conv1d.py l.73, weight_init); not replicated. Run 1 passed with PyTorch defaults.

# Head: concat pooling, then one hidden layer of 128 units
HEAD_POOLING = "concat"             # adaptive average and max pooling, concatenated, 256 features (authors' code, create_head1d l.88)
HEAD_HIDDEN = 128                   # hidden units, lin_ftrs_head [128] (authors' code, create_head1d l.88)
HEAD_DROPOUTS = (0.25, 0.5)         # dropout before the hidden and output layers, from ps_head 0.5 (authors' code, create_head1d l.88)

# Training
CHUNKIFY_TRAIN = False              # one random crop per record per epoch (authors' code, fastai_model.py l.160)
BATCH_SIZE = 128                    # (authors' code, fastai_model.py l.160)
EPOCHS = 50                         # (authors' code, fastai_model.py l.160)
LOSS = "binary_cross_entropy_with_logits"   # fastai_model.py l.160 (defaults)
OPTIMIZER = "AdamW"                 # Strodthoff et al. 2021, p.1521
WEIGHT_DECAY = 0.01                 # fastai_model.py l.160 (defaults)
MAX_LR = 0.01                       # one-cycle maximum learning rate; fastai_model.py l.160 (defaults)

# One-cycle details: fastai v1 defaults, NOT in the authors' code
ONECYCLE_PCT_START = 0.3            # fastai v1 default, not in the authors' code
ONECYCLE_DIV_FACTOR = 25            # fastai v1 default, not in the authors' code (initial LR = max / 25)
ONECYCLE_FINAL_DIV_FACTOR = 1e4     # fastai v1 default, not in the authors' code (final LR = max / (25 * 1e4))
ONECYCLE_ANNEAL = "cos"             # fastai v1 default, not in the authors' code
ONECYCLE_MOMENTUM = (0.95, 0.85)    # fastai v1 default, not in the authors' code (beta1 cycled 0.95 to 0.85)
ONECYCLE_BETA2 = 0.99               # fastai v1 default, not in the authors' code

# Evaluation
# No early stopping: the model after epoch EPOCHS is kept (authors' code, fastai_model.py l.160).
# Fold 9 is used only to log validation loss and macro AUROC each epoch.
TEST_AGGREGATION = "max"            # element-wise maximum of sigmoid outputs across a record's windows (authors' code, fastai_model.py l.175, l.180, l.300)
METRIC_MACRO_AUROC = "mean of the 5 class-wise AUROCs, sklearn roc_auc_score per class"

# Acceptance check: Strodthoff et al. 2021, Table I, p.1523 (verified)
TARGET_AUROC = 0.925
ACCEPTANCE_TOLERANCE = 0.01

# Outputs for Run 1
CNN_OUTPUT_DIR = ROOT / "results" / "run1_fcn_wang"
SMOKE_TEST_LOG = CNN_OUTPUT_DIR / "smoke_test_1epoch.txt"
TRAINING_LOG_CSV = CNN_OUTPUT_DIR / "training_log.csv"          # one row per epoch (full run)
MODEL_FINAL_PT = CNN_OUTPUT_DIR / "model_final.pt"              # weights after epoch EPOCHS (no selection)
FOLD10_PREDICTIONS_CSV = CNN_OUTPUT_DIR / "fold10_predictions.csv"  # written once, after the single fold 10 evaluation
RUN1_RESULTS_TXT = CNN_OUTPUT_DIR / "run1_results.txt"          # final report of the full run

# ---------------------------------------------------------------- 10. Baseline (Run 2, Model 0)
# Printout baseline: plain logistic regression on BASELINE_FEATURES, one model per outcome in
# OUTCOMES (binary relevance). Source for each choice: working doc, Model 0 row given.
BASELINE_CLASS_WEIGHT = "balanced"  # same as LASSO and XGBoost, for comparability (working doc, Model 0 row 9)
BASELINE_STANDARDISE = True         # scaler fitted on TRAIN_FOLDS only; coefficients reported per 1 SD (Model 0 row 10)
BASELINE_PENALTY = None             # plain, unpenalised logistic regression (Model 0 row 1)
# BASELINE_PENALTY = None is translated in the script to C = numpy.inf, following the installed
# scikit-learn version (1.9.1): since 1.8 the 'penalty' argument is deprecated and an unpenalised
# fit is requested with C = inf.
BASELINE_SOLVER = "lbfgs"           # scikit-learn default solver; supports an unpenalised fit
BASELINE_MAX_ITER = 1000            # iteration cap high enough that the convergence check tests the model, not the cap
THRESHOLD_RULE = "youden"           # set per superclass on VALIDATION_FOLD: maximise sensitivity + specificity - 1

# Input and outputs for Run 2, Model 0
RUN2_COHORT_CSV = OUTPUT_DIR / "run2.csv"                    # Run 2 cohort built by 01_prepare_data.py
BASELINE_OUTPUT_DIR = ROOT / "results" / "run2_baseline"     # all baseline outputs

# ---------------------------------------------------------------- 11. LASSO (Run 2, Model 1)
# L1-penalised logistic regression on all FEATURES (776 12SL columns), one model per outcome in
# OUTCOMES. Source for each choice: working doc, Model 1 table, row given. Age and sex are not
# inputs (Model 1 row 18); the script checks that neither is in FEATURES.
LASSO_PENALTY = "l1"                # L1 penalty, one model per superclass, each with its own tuned C (Model 1 rows 1, 12)
# LASSO_PENALTY = "l1" is translated in the script to l1_ratio = 1, following the installed
# scikit-learn version (1.9.1): since 1.8 the 'penalty' argument is deprecated (removed in 1.10)
# and a pure L1 penalty is requested with l1_ratio = 1 and C.
LASSO_CLASS_WEIGHT = "balanced"     # same as the baseline and XGBoost, for comparability (Model 1 row 13)
LASSO_STANDARDISE = True            # StandardScaler inside the pipeline, refit within every CV split, training folds only (Model 1 row 7)
LASSO_CV_FOLDS = TRAIN_FOLDS        # 8-fold CV, strat_fold 1 to 8 as the splits, each held out once; folds are patient-separated (Model 1 rows 8, 9)
LASSO_TUNING_METRIC = "roc_auc"     # AUROC chooses C, as for the primary outcome measure (Model 1 row 9)
LASSO_C_MIN = 1e-4                  # smallest C in the grid (Model 1 row 9)
LASSO_C_MAX = 100.0                 # largest C in the grid (Model 1 row 9)
LASSO_N_C = 30                      # 30 log-spaced C values, numpy.logspace(log10(min), log10(max), 30) (Model 1 row 9)
# If the best C for any class is at either end of the grid, the script stops; the grid is not widened.
# Ties in mean CV AUROC: the smallest C (stronger penalty, sparser model) is taken and the tie reported.

# Implementation choices (not in the working doc)
LASSO_SOLVER = "saga"               # implementation choice: supports L1 with an unpenalised intercept and class_weight
LASSO_WARM_START = True             # implementation choice: standard pathwise LASSO fitting, each C started from the previous solution along the increasing C path (Friedman, Hastie and Tibshirani, J Stat Softw 2010)
LASSO_MAX_ITER = 10000              # implementation choice: saga can converge slowly at large C; non-convergence stops the script
LASSO_TOL = 1e-4                    # implementation choice: scikit-learn default stopping tolerance
LASSO_N_JOBS = 5                    # implementation choice: parallel warm-start paths (one per class and split) on 6 cores; each path is seeded, so results do not depend on it
# Seed: SEED (section 7) is passed as random_state to every fit; saga uses it (Model 1 row 16).

# Output folder for Run 2, Model 1
LASSO_OUTPUT_DIR = ROOT / "results" / "run2_lasso"

# ---------------------------------------------------------------- 12. XGBoost (Run 2, Model 2)
# Gradient-boosted trees, one binary model per outcome in OUTCOMES (binary relevance), each tuned
# separately (Model 2 row 2). Source for each choice: working doc, Model 2 table, row given.
XGB_INPUTS = FEATURES_DISTINCT        # 772 12SL columns, exact duplicates removed (section 5); age and sex not inputs (row 2)
XGB_STANDARDISE = False               # no feature scaling: trees split on order, so scaling changes nothing (row 3)
XGB_SCALE_POS_WEIGHT = "neg/pos"      # negatives / positives on the training rows of each fit only, never held-out data (row 4)
XGB_CV_FOLDS = TRAIN_FOLDS            # 8 splits over strat_fold 1 to 8, each held out once; folds are patient-separated (row 5)
XGB_N_SEARCH = 50                     # randomized search: 50 combinations, sampled once with SEED, same 50 for every class (row 5)

# Search ranges (low, high) and the scale each is sampled on (row 5).
XGB_LEARNING_RATE = (0.03, 0.1)       # uniform (row 5)
XGB_MAX_DEPTH = (3, 6)                # integer, both ends included (row 5)
XGB_SUBSAMPLE = (0.6, 1.0)            # uniform (row 5)
XGB_COLSAMPLE_BYTREE = (0.5, 1.0)     # uniform (row 5)
XGB_MIN_CHILD_WEIGHT = (1.0, 10.0)    # log-uniform (row 5)
XGB_SEARCH_SPACE = {                  # name: (range, scale); sampled in this order, one vector of XGB_N_SEARCH per name (row 5)
    "learning_rate": (XGB_LEARNING_RATE, "uniform"),
    "max_depth": (XGB_MAX_DEPTH, "integer"),
    "subsample": (XGB_SUBSAMPLE, "uniform"),
    "colsample_bytree": (XGB_COLSAMPLE_BYTREE, "uniform"),
    "min_child_weight": (XGB_MIN_CHILD_WEIGHT, "log-uniform"),
}
# reg_lambda, reg_alpha and gamma are not set: XGBoost defaults (row 5).
XGB_EDGE_TOP_N = 5                    # edge check reports the best and top 5 combinations per class; the script never widens a range (row 5)

# Early stopping (rows 6, 7).
XGB_N_ESTIMATORS = 2000               # ceiling on boosting rounds (row 6)
XGB_EARLY_STOPPING_ROUNDS = 100       # stop after 100 rounds without improvement on fold 9 (row 6)
XGB_EVAL_METRIC = "auc"               # early-stopping metric (row 6)
XGB_EARLY_STOPPING_FOLD = VALIDATION_FOLD  # fold 9: early stopping and the Youden threshold only; fold 10 never used (rows 6, 7)
XGB_CEILING_MARGIN = 100              # a fit is near the ceiling if best_iteration >= XGB_N_ESTIMATORS - 100 (row 6)
# No monotonic constraints (row 9). No nested CV (row 10).
# Seed: SEED (section 7) samples the search space and is passed as random_state to every fit.

# Implementation choices (not in the working doc)
XGB_TREE_METHOD = "hist"              # implementation choice: histogram tree method
XGB_THREADS_PER_FIT = 1               # implementation choice: each fit single-threaded, so results do not depend on scheduling
XGB_N_JOBS = 5                        # implementation choice: joblib workers over (class, combination, split) tasks on 6 cores
XGB_KEEP_AWAKE_GRACE_MINUTES = 15     # implementation choice: Windows sleep stays blocked this long after a long run ends
XGB_TIME_CLASS = "CD"                 # implementation choice: class timed by --time-only (one CV fit, last CV fold held out)

# Output folders for Run 2, Model 2
XGB_OUTPUT_DIR = ROOT / "results" / "run2_xgboost"
XGB_MODELS_DIR = XGB_OUTPUT_DIR / "models"   # final models, XGBoost native JSON, for the later SHAP step (no refit needed)

# Stop if the XGBoost inputs are not exactly FEATURES_DISTINCT (same names, same order).
if list(XGB_INPUTS) != FEATURES_DISTINCT:
    raise ValueError("config.py: XGB_INPUTS must be exactly FEATURES_DISTINCT")
# Stop if any search range is empty or reversed.
_bad_ranges = [name for name, ((lo, hi), _) in XGB_SEARCH_SPACE.items() if not lo < hi]
if _bad_ranges:
    raise ValueError(f"config.py: XGB_SEARCH_SPACE ranges with low >= high: {_bad_ranges}")

# ---------------------------------------------------------------- 13. SHAP (Run 2, Model 2 explanation)
# Exact TreeSHAP for the 5 frozen XGBoost models (XGB_MODELS_DIR). No refitting, no tuning, no
# thresholds; no SHAP result feeds back into any model.
SHAP_FOLD = TEST_FOLD          # fold 10: the fold the reported performance comes from; models are frozen, nothing refitted
SHAP_SCALE = "log-odds"        # XGBoost pred_contribs=True (exact TreeSHAP, built in); additive, same scale as LASSO coefficients
SHAP_TOP_N = 20                # features shown per class in the top table, bar and beeswarm plots, and the LASSO overlap
SHAP_ADDITIVITY_TOL = 1e-4     # max |sum(SHAP) + bias - log-odds output| allowed per ECG and class; stop otherwise.
# 32-bit floats: XGBoost returns SHAP values and margins in float32; summing 772 terms over up to 576 trees gives
# rounding differences up to about 1e-5 (observed max 1.006e-05, CD). 1e-4 log-odds changes a probability by at most 2.5e-05.

# Output folder for the SHAP step
SHAP_OUTPUT_DIR = ROOT / "results" / "run2_xgboost_shap"

# Stop if the SHAP settings are not the supported design.
if SHAP_FOLD != TEST_FOLD:
    raise ValueError("config.py: SHAP_FOLD must be TEST_FOLD (frozen models, reported fold)")
if SHAP_SCALE != "log-odds":
    raise ValueError("config.py: SHAP_SCALE must be 'log-odds' (pred_contribs=True)")

# ---------------------------------------------------------------- 15. CNN (Run 2, Model 3)
# A new fcn_wang trained from scratch on the Run 2 cohort. Same architecture and hyperparameters as
# Run 1 (section 9, not duplicated here), with balanced class weights (Run 1 unweighted). Nothing from Run 1 is reused: no weights, results or
# normalisation values. Source for each choice: working doc, Model 3 table, row given.
# Row 1: fcn_wang on raw waveforms (architecture, section 9).
# Row 2: training settings follow Strodthoff 2021: 100 Hz, 2.5 s random crops, max aggregation over windows, no filtering (section 9).
CNN2_COHORT_CSV = RUN2_COHORT_CSV          # same ECGs and folds as the other Run 2 models; labels = OUTCOMES; no age or sex inputs (row 4)
CNN2_THRESHOLD_RULE = THRESHOLD_RULE       # Youden threshold per class on fold 9, evaluation as the other models (row 4)
CNN2_RECORD_SAMPLES = 1000                 # implementation choice: PTB-XL records are 10 s at 100 Hz; stop on any other shape
CNN2_TORCH_THREADS = 6                     # runs locally on CPU (row 3); torch intra-op threads, same as Run 1 (torch default on this 6-core CPU); fixed so fold 9 can be recomputed exactly
CNN2_KEEP_AWAKE_GRACE_MINUTES = 15         # implementation choice: Windows sleep stays blocked this long after a long run ends
CNN2_CLASS_WEIGHT = "balanced"             # same rule as baseline, LASSO and XGBoost; per class, computed on folds 1 to 8 only: positive weight n/(2*pos), negative weight n/(2*neg), applied per element in binary cross-entropy, so the mean weight is 1

# Output folder for Run 2, Model 3
CNN2_OUTPUT_DIR = ROOT / "results" / "run2_cnn"
CNN2_MODEL_PT = CNN2_OUTPUT_DIR / "model_final.pt"   # the only model file 08_run2_cnn.py may load

# Stop if the Run 2 CNN would write to or read from the Run 1 folder.
if CNN2_OUTPUT_DIR == CNN_OUTPUT_DIR or CNN2_MODEL_PT == MODEL_FINAL_PT:
    raise ValueError("config.py: CNN2_OUTPUT_DIR / CNN2_MODEL_PT must not be the Run 1 CNN folder or model")
if CNN2_THRESHOLD_RULE != "youden":
    raise ValueError("config.py: CNN2_THRESHOLD_RULE must be 'youden'")
if CNN2_CLASS_WEIGHT != "balanced":
    raise ValueError("config.py: CNN2_CLASS_WEIGHT must be 'balanced'")

# ---------------------------------------------------------------- 14. Combined curves (Run 2, fold 10)
# Placed after section 15 because it lists CNN2_OUTPUT_DIR. Used by 07_combined_curves.py, which only
# reads the existing fold10_predictions.csv and metrics_fold10.csv of each model; nothing is refitted.
CURVE_MODELS = [                                   # (model name, results folder); order = figure order
    ("Baseline", BASELINE_OUTPUT_DIR),
    ("LASSO", LASSO_OUTPUT_DIR),
    ("XGBoost", XGB_OUTPUT_DIR),
    ("CNN", CNN2_OUTPUT_DIR),
]
CURVE_FOLD = TEST_FOLD                             # fold 10: the reported fold
CURVE_CLASS_COLOURS = {                            # dataviz reference categorical palette, slots 1-5 in fixed order (implementation choice)
    "NORM": "#2a78d6", "MI": "#eb6834", "STTC": "#1baf7a", "CD": "#eda100", "HYP": "#e87ba4"}
FIGURES_DIR = ROOT / "results" / "figures"

# Stop if the class colours do not cover exactly OUTCOMES, in order.
if list(CURVE_CLASS_COLOURS) != OUTCOMES:
    raise ValueError("config.py: CURVE_CLASS_COLOURS keys must be exactly OUTCOMES, in order")
if CURVE_FOLD != TEST_FOLD:
    raise ValueError("config.py: CURVE_FOLD must be TEST_FOLD")

# ---------------------------------------------------------------- 16. CNN attribution (Run 2, Model 3 row 5)
# Explains the frozen Run 2 CNN (CNN2_MODEL_PT) with two attribution methods, each with a weight-
# randomisation sanity check, and measures their agreement. No retraining; nothing feeds back into any model.
# Attribution methods can be unstable and must be reported with sanity checks (Arends et al., Eur Heart J
# Digit Health 2026;7:ztag038; Adebayo et al., NeurIPS 2018).
ATTR_METHODS = ["guided_gradcam_abs", "integrated_gradients"]  # Guided Grad-CAM with absolute values: best by localisation and cardiologist ratings on PTB-XL (Suh et al., Comput Biol Med 2024;182:109088); integrated gradients (Sundararajan et al., ICML 2017): good on perturbation metrics (Suh 2024), sums exactly to the change in output (row 5)
ATTR_FOLD = TEST_FOLD             # fold 10, frozen model; same fold as the XGBoost SHAP (row 5)
ATTR_TARGET = "logit"             # attributions on the class logit, same scale as SHAP (row 5)
GRADCAM_LAYER = "features.8"      # output of the last conv block, after its ReLU; 249 samples (even kernel 8), resized to 250 by linear interpolation (row 5)
IG_BASELINE = "zeros"             # flat line at the training mean after normalisation (row 5)
IG_STEPS = 400                    # 400 intervals (401 points), trapezoid rule (row 5); chosen so the IG completeness check holds (Sundararajan 2017)
IG_COMPLETENESS_TOL = 0.05        # |sum(IG) - (logit(x) - logit(baseline))| <= 5% of max(|logit(x) - logit(baseline)|, IG_COMPLETENESS_FLOOR) ... (row 5)
IG_COMPLETENESS_FLOOR = 0.1       # relative error is undefined as Δlogit approaches 0; for |Δlogit| < 0.1 the allowed error is fixed at 0.005 logit
IG_CHUNK_POINTS = 51              # implementation choice: IG points evaluated per chunk (memory only; gradients summed over chunks)
IG_COMPLETENESS_MIN_SHARE = 0.95  # ... for at least 95% of explained windows; stop otherwise (row 5); pooled across classes; per-class pass shares are reported
ATTR_N_EXAMPLES = 3               # example ECGs per class, true positives drawn with default_rng(SEED) (row 5)
ATTR_N_RANDOMISATION = 50         # further true positives per class for the cascading weight-randomisation check (Adebayo 2018; Arends 2026) (row 5)
ATTR_RANDOMISATION_LAYERS = [     # cascade order, output layer back to the first conv layer, one module per step (row 5)
    "head.6", "head.4", "head.2", "head.0", "features.7", "features.6",
    "features.4", "features.3", "features.1", "features.0"]
ATTR_BATCH_WINDOWS = 8            # implementation choice: windows per attribution batch (IG runs 51 points per window); memory only
ATTR_OUTPUT_DIR = ROOT / "results" / "run2_cnn_attribution"

# Stop if the attribution settings are not the supported design.
if ATTR_METHODS != ["guided_gradcam_abs", "integrated_gradients"]:
    raise ValueError("config.py: ATTR_METHODS must be ['guided_gradcam_abs', 'integrated_gradients']")
if ATTR_FOLD != TEST_FOLD or ATTR_TARGET != "logit" or IG_BASELINE != "zeros":
    raise ValueError("config.py: ATTR_FOLD must be TEST_FOLD, ATTR_TARGET 'logit', IG_BASELINE 'zeros'")

# ---------------------------------------------------------------- 17. Attribution checks (10, 11)
# Read-only checks of the Run 2 CNN attribution (amplitude comparison, signed-IG randomisation).
ATTR_CHECK_N_BOOT = 2000          # patient-level bootstrap for the amplitude excess; 2,000 resamples, default_rng(SEED)
ATTR_CHECK_OUTPUT_DIR = ROOT / "results" / "run2_cnn_attribution_checks"

if ATTR_CHECK_OUTPUT_DIR in (ATTR_OUTPUT_DIR, CNN2_OUTPUT_DIR):
    raise ValueError("config.py: ATTR_CHECK_OUTPUT_DIR must differ from ATTR_OUTPUT_DIR and CNN2_OUTPUT_DIR")

# ---------------------------------------------------------------- 18. Bootstrap (13): Layer 1 intervals, Layer 2 selection
# Shared patient-level resamples of folds VALIDATION_FOLD and TEST_FOLD, reused by every model and by Layer 2.
BOOT_N = BOOTSTRAP_ITERATIONS     # 10,000 resamples (working doc, Reporting row 8)
BOOT_SEED = SEED                  # 50; one numpy default_rng for both folds (working doc, Reporting row 8)
BOOT_UNIT = PATIENT_COLUMN        # "patient_id": all ECGs of a drawn patient enter together (Efron and Tibshirani 1993; Davison and Hinkley 1997)
BOOT_STRATA = SEX_COLUMN          # "sex": patients resampled with replacement within each sex, same size as that sex's patient count, so later sex comparisons follow the two-sample bootstrap (Hesterberg, Am Stat 2015; Efron and Tibshirani 1993)
BOOT_CI = (2.5, 97.5)             # percentile interval, in percent (Efron and Tibshirani 1993)
BOOT_SKIP_FLAG = 0.05             # a metric undefined in a resample (no positives or no negatives) is skipped there only; interval flagged as unreliable if more than this share is skipped
BOOT_MODELS = CURVE_MODELS        # the four Layer 1 models and their result folders (Baseline, LASSO, XGBoost, CNN), from section 14
LAYER2_CANDIDATES = ["Baseline", "LASSO", "XGBoost"]  # in order of simplicity (working doc, Layer 2 model-selection rule)
LAYER2_METRIC = "macro AUROC"     # on fold VALIDATION_FOLD (working doc, Layer 2 model-selection rule)
BOOT_KEEP_AWAKE_GRACE_MINUTES = 0 # implementation choice: Windows sleep blocked from the start of the run, released when it ends
BOOT_N_JOBS = -1                  # implementation choice: joblib workers (all cores); the resamples are fixed first, so results do not depend on it
BOOT_OUTPUT_DIR = ROOT / "results" / "bootstrap"

# Stop if the bootstrap settings are not the supported design.
if not set(LAYER2_CANDIDATES) <= {name for name, _ in BOOT_MODELS}:
    raise ValueError("config.py: LAYER2_CANDIDATES must be model names in BOOT_MODELS")
if BOOT_OUTPUT_DIR in {folder for _, folder in BOOT_MODELS} | {ATTR_OUTPUT_DIR, ATTR_CHECK_OUTPUT_DIR, SHAP_OUTPUT_DIR, FIGURES_DIR}:
    raise ValueError("config.py: BOOT_OUTPUT_DIR must differ from every existing results folder")

# ---------------------------------------------------------------- 19. Layer 2 (14): sex and age band, fold 10
# Working doc, Layer 2 analysis: the sex gap is primary; per-class by sex and all age-band results are
# descriptive (estimates with 95% intervals, no significance testing).
LAYER2_MODELS = [("XGBoost", XGB_OUTPUT_DIR),     # selected classical model (results/bootstrap/layer2_selection.csv; checked at run time)
                 ("CNN", CNN2_OUTPUT_DIR)]        # Model 3 (working doc, Layer 2 analysis)
LAYER2_FOLD = TEST_FOLD                           # fold 10: the reported fold (working doc, Layer 2 analysis)
LAYER2_SEX_GAP = (1, 0)                           # gap = women minus men, codes from SEX_CODING (1 = female, 0 = male) (working doc, Layer 2 analysis)
LAYER2_PRIMARY = ("macro", "AUROC")               # primary: macro AUROC sex gap per model (working doc, Layer 2 analysis)
LAYER2_AGE_BANDS = [label for label, _ in AGE_BANDS]  # age_band labels from section 6, in order (descriptive)
LAYER2_RESAMPLES = BOOT_OUTPUT_DIR / "resamples_fold10.npz"  # shared resamples from 13 (section 18); no new draws; BOOT_CI, BOOT_SKIP_FLAG, BOOT_N_JOBS reused
LAYER2_OUTPUT_DIR = ROOT / "results" / "layer2"

# Stop if the Layer 2 settings are not the supported design.
if SEX_CODING.get(LAYER2_SEX_GAP[0]) != "female" or SEX_CODING.get(LAYER2_SEX_GAP[1]) != "male":
    raise ValueError("config.py: LAYER2_SEX_GAP must be (female code, male code) under SEX_CODING")
if LAYER2_FOLD != TEST_FOLD:
    raise ValueError("config.py: LAYER2_FOLD must be TEST_FOLD")
if LAYER2_OUTPUT_DIR in {folder for _, folder in BOOT_MODELS} | {BOOT_OUTPUT_DIR}:
    raise ValueError("config.py: LAYER2_OUTPUT_DIR must differ from the model and bootstrap folders")

# ---------------------------------------------------------------- 21. LVH agreement analysis
# A separate analysis: how well four guideline voltage criteria, the 12SL program and two learned
# models agree with the cardiologists' LVH call, overall and by sex and age band. The five superclass
# outcomes (section 4) are untouched; LVH here is a single binary outcome used only in this analysis.

# ---- Cohort (rule A)
# Conduction abnormalities that widen or distort the QRS make voltage criteria uninterpretable, and
# pre-excitation does the same, so an ECG called any of these by either reader is excluded.
LVH_EXCLUDE_SCP = ["CLBBB", "CRBBB", "WPW"]   # PTB-XL scp_codes, any likelihood; complete forms only
# 12SL acronyms for the same three. 12SL separates complete from incomplete (ILBBB 465, IRBBB 445),
# which are NOT excluded, and gives pre-excitation three acronyms (WPW 304, WPWA 300, WPWB 302).
LVH_EXCLUDE_12SL = ["LBBB", "RBBB", "WPW", "WPWA", "WPWB"]
LVH_AUTOGEN_COLUMN = "initial_autogenerated_report"  # fold 10 rows with this True are not evaluated (rule B5)

# ---- Cardiologist label (rule C6)
# LVH = 1 when scp_codes carries the LVH statement at likelihood >= 50; everything else (below 50,
# 0, or no LVH statement) is 0. Observed likelihoods in this cohort are only 15, 35, 50, 80 and 100.
LVH_LABEL_CODE = "LVH"
LVH_LABEL_MIN_LIKELIHOOD = 50
LVH_LABEL_SENSITIVITY_CUTS = [80, 100]  # rule F14: the same models and thresholds, relabelled
LVH_LABEL_COLUMN = "lvh_label"          # column written by 15 and used by every later script
# VCLVH ("voltage criteria (QRS) for LVH") is a form statement, not diagnostic, and is not part of the
# label; its counts are reported descriptively only (Pauleen's decision, approved default 3).
LVH_FORM_CODE = "VCLVH"

# ---- 12SL as exported (rule D8)
LVH_12SL_POSITIVE = ["LVH", "LVH2", "BIVH"]   # 540 voltage criteria for LVH, 541 LVH, 570 biventricular hypertrophy
LVH_12SL_NOT_LVH = ["QRSV", "LVH3"]           # 542 minimal and 548 moderate voltage criteria, "may be normal variant"
LVH_12SL_SENSITIVITY_POSITIVE = LVH_12SL_POSITIVE + LVH_12SL_NOT_LVH  # rule F16
LVH_12SL_CRITERIA = ["RAVL", "SOKOLYON", "CORNPROD", "ROMESTES"]  # 530, 531, 533, 534: the criteria 12SL prints
# 12SL prints the criteria that fired in parentheses after the statement. The exported statement list
# tokenises those parentheses, so the fired criteria are the tokens between LPAREN and RPAREN.
LVH_PAREN_OPEN = "LPAREN"
LVH_PAREN_CLOSE = "RPAREN"
LVH_PAREN_SEP = "COMMA"
LVH_12SL_AGE_RULE_MIN = 35   # rule E12(c): 12SL applies its own age rules below 35, so the 12SL sex gap
                             # is reported both on everyone and with ages under 35 removed
LVH_12SL_STATEMENTS_CSV = FEATURE_ROOT / "labels" / "12sl_statements.csv"
LVH_12SL_MAPPING_CSV = FEATURE_ROOT / "labels" / "mapping" / "12slv23ToSNOMED.csv"

# ---- Amplitudes (rule D7)
LVH_LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
# 12SL's own peak columns: Max_R_Ampl_X = "maximum of the R or R'", Max_S_Ampl_X = "maximum of the
# Q, S, or S'" (PTB-XL+ features/feature_description.csv). Max_S_Ampl is therefore the deepest negative
# deflection including a QS complex, which 12SL stores with its depth in Q_Amp_X and S_Amp_X = 0.
LVH_AMP_R_TEMPLATE = "Max_R_Amp_{lead}"
LVH_AMP_S_TEMPLATE = "Max_S_Amp_{lead}"
# These two columns are stored in microvolts as positive magnitudes: feature_description.csv states the
# unit as mV but leaves consistent_units_12sl at 1, so the conversion was never applied. Verified on all
# 21,799 ECGs and all 12 leads, 0 mismatches: Max_S_Amp_X/1000 == max(|Q_Amp_X|, |S_Amp_X|, |Sp_Amp_X|)
# and Max_R_Amp_X/1000 == max(R_Amp_X, Rp_Amp_X). Confirmed again by check G17 (R in aVL reproduces
# 12SL's own RAVL flag exactly).
LVH_AMP_TO_MV = 0.001

# Criteria. "terms" is a list of (wave, lead) amplitudes summed in mV, except Peguero-Lo Presti, whose
# rule needs the deepest lead and is named here and implemented as one step in 15_lvh_cohort.py.
# "threshold" is per sex code (SEX_CODING: 0 male, 1 female). "comparison" is as each source writes it.
LVH_CRITERIA = {
    "Sokolow-Lyon": {
        "terms": [("S", "V1"), ("R", "V5")],
        "threshold": {0: 3.5, 1: 3.5},
        "comparison": ">",
        "source": "ESC 2024 Figure 12, p.3949: S V1 + R V5 > 35 mm, lead V5 only",
    },
    "R in aVL": {
        "terms": [("R", "aVL")],
        "threshold": {0: 1.1, 1: 1.1},
        "comparison": ">=",
        "source": "ESC 2024: R aVL >= 11 mm",
    },
    "Cornell voltage": {
        "terms": [("R", "aVL"), ("S", "V3")],
        "threshold": {0: 2.8, 1: 2.0},
        "comparison": ">",
        "source": "ESC 2024: R aVL + S V3 > 28 mm men, > 20 mm women",
    },
    "Peguero-Lo Presti": {
        "terms": "peguero",
        "threshold": {0: 2.8, 1: 2.3},
        "comparison": ">=",
        "source": "Peguero et al., JACC 2017, p.1696: deepest S in any lead + S V4, "
                  ">= 2.8 mV men, >= 2.3 mV women; the V4 amplitude is doubled when V4 is the deepest lead",
    },
}
LVH_PEGUERO_V4_LEAD = "V4"      # the lead whose amplitude is doubled when it is itself the deepest
LVH_PEGUERO_V4_FACTOR = 2       # Peguero et al. 2017, p.1696

# Descriptive variant, reported as one line and never used as a rule: the "S V1 + max(R V5, R V6)"
# form of Sokolow-Lyon comes from Peguero et al. 2017 and from 12SL, not from ESC 2024 (Pauleen, 2026-11-24).
LVH_SOKOLOW_V6_VARIANT_LEADS = ["V5", "V6"]
LVH_SOKOLOW_V6_VARIANT_SOURCE = ("Peguero et al., JACC 2017 and the 12SL program; NOT ESC 2024, "
                                 "which specifies lead V5 only (Figure 12, p.3949)")

# Descriptive check, reported and never used as a rule (Pauleen, 2026-11-24): how many ECGs change
# positive/negative status under each S-using criterion if S is taken strictly as the deeper of S, S'
# and a QS complex, counting Q only when the lead has no R and no R'. Needs the signed per-wave columns.
LVH_STRICT_S_TEMPLATES = {"S": "S_Amp_{lead}", "Sp": "Sp_Amp_{lead}", "Q": "Q_Amp_{lead}",
                          "R": "R_Amp_{lead}", "Rp": "Rp_Amp_{lead}"}
LVH_STRICT_S_CRITERIA = ["Sokolow-Lyon", "Cornell voltage", "Peguero-Lo Presti"]  # the criteria that use an S term

# ---- Sources and measures (rule E)
LVH_CRITERIA_SOURCES = list(LVH_CRITERIA)                 # the four guideline criteria, in report order
LVH_12SL_SOURCE = "12SL"
LVH_MODEL_SOURCES = ["XGBoost", "CNN"]                    # the two learned models (rule D9)
LVH_SOURCES = LVH_CRITERIA_SOURCES + [LVH_12SL_SOURCE] + LVH_MODEL_SOURCES
# Rule E10. Agreement measures computed from the 2x2 table against the cardiologist label.
LVH_MEASURES = ["TP", "FP", "TN", "FN", "observed_agreement", "kappa", "ac1",
                "fn_proportion", "fp_proportion"]
LVH_MODEL_EXTRA_MEASURES = ["AUROC"]   # models only: the criteria and 12SL are binary, so AUROC is degenerate
LVH_DISCORDANCE_MEASURES = ["fn_proportion", "fp_proportion"]  # the two the gap analyses use (rule E12a)
LVH_SEX_GAP = LAYER2_SEX_GAP           # (female code, male code): gap = women minus men, as in section 19
LVH_AGE_BANDS = LAYER2_AGE_BANDS       # the four band labels from section 6, in order
LVH_STRATA = ["overall", "sex", "age_band"]   # rule E11

# ---- Statistics (rule E13)
LVH_BOOT_N = BOOTSTRAP_ITERATIONS      # 10,000 resamples, as everywhere else in this project
LVH_BOOT_SEED = SEED                   # 50
LVH_BOOT_UNIT = PATIENT_COLUMN         # patients resampled, not ECGs
LVH_BOOT_STRATA = SEX_COLUMN           # sex-stratified, same method as 13_bootstrap.py
LVH_BOOT_CI = BOOT_CI                  # (2.5, 97.5) percentile interval
LVH_BOOT_SKIP_FLAG = BOOT_SKIP_FLAG    # a measure undefined in a resample is skipped there and counted
LVH_GEE_FAMILY = "binomial"            # rule E13
LVH_GEE_LINK = "logit"
LVH_GEE_CORRELATION = "exchangeable"
LVH_GEE_CLUSTER = PATIENT_COLUMN
# Formula template; the script fills the three reference levels from the settings below, so no level
# is written twice. source x sex is the interaction rule E13 asks for; age band enters additively.
LVH_GEE_FORMULA = ("outcome ~ C(source, Treatment(reference={source_ref!r}))"
                   " * C(sex, Treatment(reference={sex_ref}))"
                   " + C(age_band, Treatment(reference={band_ref!r}))")
LVH_GEE_SOURCE_REFERENCE = "Sokolow-Lyon"       # approved default 7: first criterion is the reference level
LVH_GEE_BAND_REFERENCE = LVH_AGE_BANDS[0]       # "18 to 39", the youngest band
LVH_GEE_SEX_REFERENCE = LVH_SEX_GAP[1]          # the male code, so the sex term reads women versus men
LVH_GEE_MODELS = [("missed", "cardiologist-positive ECGs, outcome: the source called it negative"),
                  ("false_call", "cardiologist-negative ECGs, outcome: the source called it positive")]

# ---- Sensitivity analyses (rule F) and checks (rule G)
LVH_ONE_PER_PATIENT_SEED = SEED        # rule F15: one numpy default_rng(SEED); patients in ascending
                                       # patient_id, one of each patient's ECGs drawn uniformly
LVH_CHECK_RAVL_MIN_AGREEMENT = 0.99    # rule G17: computed R in aVL vs 12SL's RAVL flag among ECGs with
                                       # any 12SL LVH statement; differences are expected only from >= vs >
LVH_KEEP_AWAKE_GRACE_MINUTES = 15      # one keep-awake for the whole run, released this long after it ends

# ---- Models (rule D9): the same methods as 05 and 08, on the single LVH outcome
LVH_XGB_INPUTS = FEATURES_DISTINCT     # 772 12SL columns (section 5); age and sex are not inputs
# Rule G19 edge check: a best hyperparameter sits at a range edge when its position on the sampling
# scale is 0 or 1 within this tolerance. Continuous ranges never land exactly on an edge; max_depth
# is an integer range, so its ends (3 and 6) do occur. If the best combination has any value at an
# edge, the best combination with no value at an edge is compared with it: a gap smaller than the
# best combination's CV SD is reported and the run continues, otherwise the run stops.
LVH_XGB_EDGE_POSITION_TOLERANCE = 1e-9
LVH_CNN_COHORT_SOURCE = "lvh_cohort.csv"

# ---- Outputs
LVH_OUTPUT_DIR = ROOT / "results" / "lvh"
LVH_XGB_OUTPUT_DIR = ROOT / "results" / "lvh_xgboost"
LVH_CNN_OUTPUT_DIR = ROOT / "results" / "lvh_cnn"
# Each learned LVH model's results folder, matched by name, never by list position: reordering
# LVH_MODEL_SOURCES must not swap one model's predictions and threshold onto the other's name.
LVH_MODEL_OUTPUT_DIRS = {"XGBoost": LVH_XGB_OUTPUT_DIR, "CNN": LVH_CNN_OUTPUT_DIR}
LVH_COHORT_CSV = LVH_OUTPUT_DIR / "lvh_cohort.csv"          # per-ECG, never committed
LVH_RESAMPLES = LVH_OUTPUT_DIR / "resamples_lvh_fold10.npz"  # per-patient draws, never committed
LVH_CNN_MODEL_PT = LVH_CNN_OUTPUT_DIR / "model_final.pt"     # the only model file 17 may load

# Stop if the LVH settings are not the supported design.
if LVH_LABEL_MIN_LIKELIHOOD not in (50, 80, 100):
    raise ValueError("config.py: LVH_LABEL_MIN_LIKELIHOOD must be an observed PTB-XL likelihood")
if SEX_CODING.get(LVH_SEX_GAP[0]) != "female" or SEX_CODING.get(LVH_SEX_GAP[1]) != "male":
    raise ValueError("config.py: LVH_SEX_GAP must be (female code, male code) under SEX_CODING")
if set(LVH_12SL_POSITIVE) & set(LVH_12SL_NOT_LVH):
    raise ValueError("config.py: LVH_12SL_POSITIVE and LVH_12SL_NOT_LVH must not overlap")
if len(LVH_LEADS) != CNN_LEADS or len(set(LVH_LEADS)) != CNN_LEADS:
    raise ValueError(f"config.py: LVH_LEADS must be {CNN_LEADS} distinct leads")
if LVH_PEGUERO_V4_LEAD not in LVH_LEADS:
    raise ValueError("config.py: LVH_PEGUERO_V4_LEAD must be one of LVH_LEADS")
if set(LVH_MODEL_OUTPUT_DIRS) != set(LVH_MODEL_SOURCES):
    raise ValueError("config.py: LVH_MODEL_OUTPUT_DIRS must name exactly the models in LVH_MODEL_SOURCES "
                     f"(missing folder for {sorted(set(LVH_MODEL_SOURCES) - set(LVH_MODEL_OUTPUT_DIRS))}, "
                     f"folder for unknown model {sorted(set(LVH_MODEL_OUTPUT_DIRS) - set(LVH_MODEL_SOURCES))})")
if LVH_GEE_SOURCE_REFERENCE not in LVH_SOURCES:
    raise ValueError("config.py: LVH_GEE_SOURCE_REFERENCE must be one of LVH_SOURCES")
if LVH_GEE_BAND_REFERENCE not in LVH_AGE_BANDS:
    raise ValueError("config.py: LVH_GEE_BAND_REFERENCE must be one of LVH_AGE_BANDS")
if not set(LVH_STRICT_S_CRITERIA) <= set(LVH_CRITERIA):
    raise ValueError("config.py: LVH_STRICT_S_CRITERIA must name criteria in LVH_CRITERIA")
# Every criterion needs a per-sex threshold for every sex code, a comparison and a source.
for _name, _c in LVH_CRITERIA.items():
    if set(_c["threshold"]) != set(SEX_CODING):
        raise ValueError(f"config.py: LVH_CRITERIA['{_name}'] threshold must cover every SEX_CODING code")
    if _c["comparison"] not in (">", ">="):
        raise ValueError(f"config.py: LVH_CRITERIA['{_name}'] comparison must be '>' or '>='")
    if not _c.get("source"):
        raise ValueError(f"config.py: LVH_CRITERIA['{_name}'] needs a source")
# The LVH folders must not collide with any existing results folder.
_lvh_dirs = {LVH_OUTPUT_DIR, LVH_XGB_OUTPUT_DIR, LVH_CNN_OUTPUT_DIR}
if len(_lvh_dirs) != 3 or _lvh_dirs & ({folder for _, folder in CURVE_MODELS}
                                       | {BOOT_OUTPUT_DIR, LAYER2_OUTPUT_DIR, SHAP_OUTPUT_DIR,
                                          ATTR_OUTPUT_DIR, ATTR_CHECK_OUTPUT_DIR, FIGURES_DIR,
                                          CNN_OUTPUT_DIR, OUTPUT_DIR, APP_DIR}):
    raise ValueError("config.py: the three LVH folders must be distinct and differ from every existing folder")

# ---------------------------------------------------------------- 20. Layer 3 app (case viewer)
# Two pages. Page 1 lists the APP_N_CASES real fold 10 ECGs by number and patient profile, with no
# case open. Page 2 shows one case: its 12-lead tracing beside the cardiologists' five-superclass
# labels with each model's call (main analysis), and below them the LVH call of the cardiologists,
# four guideline criteria, 12SL and the two LVH models (LVH agreement analysis).
#
# This section sits last in the file although it is numbered 20, because it builds on section 19 (the
# two five-class models) and on section 21 (the LVH cohort, criteria, sources and LVH models). Python
# reads top to bottom, so it cannot be placed before the settings it uses. APP_DIR itself is defined
# in section 1 with the other folders, because section 21's folder guard needs it.
#
# The app is read only: it reads the existing fold 10 predictions, the existing fold 9 thresholds,
# the existing LVH cohort table and the raw PTB-XL records. Nothing is refitted, no model file is
# loaded, no score is recomputed and no file under results/ is written.
APP_CASES_CSV = APP_DIR / "cases.csv"        # per-ECG, never committed (.gitignore: app/cases.csv)
APP_CASES_TXT = APP_DIR / "cases.txt"        # counts and settings only, committable

# Where the ECG signal and the record metadata come from.
# "local"     : the PTB-XL 1.0.3 copy already on this machine (PTBXL_DIR, DATABASE_CSV). No network
#               access of any kind. This is the only implemented path.
# "physionet" : live loading with wfdb pn_dir = APP_PHYSIONET_PN_DIR. A future option only, if the app
#               is ever deployed, and that is Pauleen's decision. Not implemented: app/app.py stops if
#               APP_DATA_SOURCE is anything other than "local".
APP_DATA_SOURCE = "local"
APP_PHYSIONET_PN_DIR = "ptb-xl/1.0.3"        # unused while APP_DATA_SOURCE is "local"

# ---- Case selection
# The cases are drawn from the LVH evaluation set exactly as 15_lvh_cohort.py defines it: fold
# TEST_FOLD, the LVH cohort exclusions applied, and the rows with LVH_AUTOGEN_COLUMN = True removed
# (15_lvh_cohort.py l.219). The cohort is not rebuilt here; the column below is read as written.
APP_FOLD = TEST_FOLD                              # fold 10, the held-out test fold
APP_CASE_SOURCE_CSV = LVH_COHORT_CSV              # results/lvh/lvh_cohort.csv, written by 15
APP_CASE_SOURCE_FLAG = "eval_fold10"              # 1 marks the LVH evaluation set (15 l.219)
APP_N_CASES = 8                                   # one ECG per cell in APP_CELLS
APP_SEED = SEED                                   # 50; one numpy default_rng, cells drawn in order

# LVH yes/no is the cardiologist label at LVH_LABEL_MIN_LIKELIHOOD (50) or more, as 15 wrote it.
APP_LVH_LABEL_COLUMN = LVH_LABEL_COLUMN
# The age band comes from the age_band column of the cohort, which 01_prepare_data.py l.406 cuts from
# the age AFTER the 300 to 90 recode (l.337). "age_recoded" in that table is only the 0/1 flag marking
# which rows the recode touched (01_prepare_data.py l.158), so it is not the column to band on.
APP_AGE_BAND_COLUMN = "age_band"

# Sex code lookup, so the cells below never write 0 or 1 directly (SEX_CODING, section 6).
APP_SEX_CODE = {label: code for code, label in SEX_CODING.items()}

# The APP_N_CASES cells, in draw order: (case number, age band, LVH label, sex code). One ECG is drawn
# at random per cell. The sexes alternate so that every age band shows one woman and one man and both
# LVH answers (Pauleen, 2026-11-25). The first cell is LVH yes in a man rather than a woman because
# the fold 10 evaluation set holds no woman aged 18 to 39 with an LVH label.
APP_CELLS = [
    (1, AGE_BANDS[0][0], 1, APP_SEX_CODE["male"]),
    (2, AGE_BANDS[0][0], 0, APP_SEX_CODE["female"]),
    (3, AGE_BANDS[1][0], 1, APP_SEX_CODE["female"]),
    (4, AGE_BANDS[1][0], 0, APP_SEX_CODE["male"]),
    (5, AGE_BANDS[2][0], 1, APP_SEX_CODE["male"]),
    (6, AGE_BANDS[2][0], 0, APP_SEX_CODE["female"]),
    (7, AGE_BANDS[3][0], 1, APP_SEX_CODE["female"]),
    (8, AGE_BANDS[3][0], 0, APP_SEX_CODE["male"]),
]
APP_CASE_LABEL = "Case {n}"                       # the tile title and the case heading; never an id

# ---- Models and the call rule
# A call is positive when the score is at or above that model's own fold VALIDATION_FOLD Youden
# threshold, exactly as scripts/05_run2_xgboost.py l.459 and scripts/08_run2_cnn.py l.306
# (function `thresholded`). The scores and thresholds are read from the files; nothing is recomputed.
APP_CALL_RULE = "prob >= threshold"
APP_CLASS_MODELS = LAYER2_MODELS                  # [("XGBoost", ...), ("CNN", ...)], five superclasses
APP_LVH_MODELS = [("XGBoost LVH", LVH_XGB_OUTPUT_DIR),   # the LVH-only models from section 21
                  ("CNN LVH", LVH_CNN_OUTPUT_DIR)]
APP_LVH_PROB_COLUMN = "prob_lvh"                  # column in each LVH fold10_predictions.csv
APP_LVH_THRESHOLD_OUTCOME = LVH_LABEL_COLUMN      # the "outcome" row to read in thresholds.csv
APP_SCORE_DECIMALS = 2                            # the score to two decimals
APP_CALL_YES = "Yes"
APP_CALL_NO = "No"
# A model cell while the "Show scores" toggle is on: the call, a space, then the score ("Yes 0.66").
APP_CALL_WITH_SCORE = "{call} {score}"

# ---- Page 1 (home): the eight cases
# The app opens here with no case selected, in a narrow centred column. Each case is a card showing
# its number, its name and the patient profile (sex and age band); the whole card is one link that
# opens that case. No record id is ever shown, and none is ever put in the URL.
APP_HOME_KICKER = "EXSU 500 · Group 10"
APP_HOME_SUBTITLE = "Select a case to open it."
APP_HOME_COLUMNS = 4                              # a 4 by 2 grid of the APP_N_CASES cards
APP_HOME_NUMBER_FORMAT = "{n:02d}"                # the small number on each card: 01 to 08
APP_HOME_PROFILE_JOINER = " · "                   # between the sex and the age band
APP_HOME_MAX_WIDTH_PX = 600                       # the centred column the home page sits in
# How the empty space on the home page is shared out, above the block and below it (Pauleen,
# 2026-12-03): 1 and 2 puts a third of it above and two thirds below, so the cards sit a little
# above the middle of the window. app/app.py writes these as the two shares of a flex column, so
# the ratio holds at any window height rather than at one height only.
APP_HOME_SPACE_ABOVE = 1
APP_HOME_SPACE_BELOW = 2
APP_HOME_GAP_PX = 12                              # between the cards, both ways
APP_BACK_LABEL = "Home"                           # the link back to page 1
# How a page is opened. The card is a plain link to "?<APP_QUERY_KEY>=<case number>" and the back
# link is a plain link to "?", so the whole card is clickable with no JavaScript and no overlay, and
# the browser gives it keyboard focus for free. The URL is the source of truth.
# APP_STATE_KEY is the fallback, read only when there is no query parameter: streamlit.testing
# AppTest (1.67) cannot set query parameters, so that is how the headless test opens a case.
APP_QUERY_KEY = "case"
APP_STATE_KEY = "open_case"

# ---- Page 2 (case): the left column
APP_SCORES_TOGGLE = "Show scores"                 # off by default
APP_DIAGNOSIS_LABEL = "Original diagnosis"
APP_SEX_LABEL = "Sex"
APP_AGE_LABEL = "Age band"
APP_DIAGNOSIS_SEPARATOR = ", "
APP_DIAGNOSIS_NONE = "None"                       # no superclass labelled 1 (not possible in this
                                                  # cohort, which keeps only ECGs with at least one)
APP_SEX_DISPLAY = {code: label.capitalize() for code, label in SEX_CODING.items()}
# The age band labels as the page shows them. A plain hyphen, like every other label in this
# project (Pauleen, 2026-11-26). The earlier exception that let these four strings carry an
# em dash is withdrawn, so CLAUDE.md's no-dash rule now holds here with nothing excepted.
APP_AGE_BAND_DISPLAY = {
    AGE_BANDS[0][0]: "18-39",
    AGE_BANDS[1][0]: "40-60",
    AGE_BANDS[2][0]: "61-75",
    AGE_BANDS[3][0]: "over 75",
}

# ---- Page 2: the main analysis grid (five superclasses)
APP_LEFT_KICKER = "Main analysis"
APP_LEFT_HEADING = "Five diagnostic classes"
# Column headings. The first is the class name; the second is the cardiologists' call, which every
# model cell is coloured against; the rest are the APP_CLASS_MODELS names, checked below.
APP_LEFT_COLUMNS = ["Class", "Reference", "XGBoost", "CNN"]
APP_REFERENCE_HEADING = APP_LEFT_COLUMNS[1]       # drawn in APP_HEADING_COLOUR, not grey
# The grid fills the width of its column (Pauleen, 2026-11-26): the class name takes this share
# and the three call columns split the rest equally, with their values centred under their headings.
APP_CLASS_NAME_WIDTH_PCT = 28
APP_CLASS_ROW_GAP_PX = 22                         # generous row spacing, so the block runs down
                                                  # alongside the tracing in the left column
APP_COLUMN_RATIO = [1.25, 1.0]                    # left (tracing) to right (main analysis)
APP_COLUMN_GAP_PX = 26

# ---- Page width and the two points where the layout changes (Pauleen, 2026-11-26)
# Above APP_BREAKPOINT_STACK_PX the case page is two columns and the LVH analysis is four.
# Below it the two columns stack, tracing first, and the LVH analysis becomes two by two.
# Below APP_BREAKPOINT_SINGLE_PX everything is one column. The home page keeps its own narrow
# centred column at every width, dropping to two cards per row below the lower breakpoint.
APP_CONTENT_MAX_PX = 1400                         # the case page content, centred in wider windows
APP_BREAKPOINT_STACK_PX = 900                      # low enough that the two columns hold on a
                                                  # half screen laptop window, about 960 px wide
                                                  # (Pauleen, 2026-12-03)
APP_BREAKPOINT_SINGLE_PX = 700
# Once the page stacks, the tracing no longer has a column to limit it, so it is capped and centred
# rather than run the full width of the page, and the blocks are drawn closer together than
# Streamlit's own 16 px so the stacked page stays compact (Pauleen, 2026-12-03).
APP_PLOT_STACKED_MAX_PX = 600
APP_STACKED_BLOCK_GAP_PX = 10

# A window at least APP_BREAKPOINT_FIT_PX wide and APP_FIT_MIN_HEIGHT_PX tall shows the case page
# exactly as tall as itself: the tracing takes whatever height the other blocks leave and the page
# does not scroll. A smaller window keeps the page at its natural height and scrolls instead, with
# the two columns still side by side down to APP_BREAKPOINT_STACK_PX (Pauleen, 2026-12-03). The
# browser does the sizing itself, from these settings and the CSS in app/app.py: no measurement and
# no JavaScript is involved.
#
# The height is where the limit really lies, so it is a setting of its own. Measured on this build
# in the browser: the blocks that cannot shrink (the Home row, the header, the LVH analysis, the
# footnote, the gaps and the page padding) come to 598 px, and the five-class table needs 326 px,
# which is the least the row beside it can be. 598 + 326 = 924 px of window, rounded up to 940 so
# that a few pixels of difference between one case and the next cannot cross it. Any change to the
# type sizes, to APP_CLASS_ROW_GAP_PX or to the blocks above and below changes those two numbers,
# so this one is remeasured with them: too low and the five-class table would run off the bottom of
# its column and into the LVH analysis, which is what the browser check reports.
APP_BREAKPOINT_FIT_PX = 1500
APP_FIT_MIN_HEIGHT_PX = 940
APP_PAGE_PADDING_PX = {"top": 12, "right": 20, "bottom": 12, "left": 20}
APP_BLOCK_GAP_PX = 14                             # between the blocks down the case page
APP_PLOT_MIN_DISPLAY_PX = 170                     # the tracing never shrinks past this; if the rest
                                                  # of the page cannot fit above it, the page
                                                  # scrolls and the check reports by how much
APP_HEADER_FIELD_GAP_PX = 52                      # between the three fields in the centred header
# Clear space between the header block and the row below it, so nothing in the header can sit
# against the top of the tracing (Pauleen, 2026-11-26). APP_BLOCK_GAP_PX already separates the
# blocks, so app/app.py adds only the difference between the two.
APP_HEADER_GAP_PX = 24
APP_CAPTION_GAP_PX = 4                            # between the tracing and its caption
APP_HEADER_STACK_GAP_PX = 10                      # between the three header fields once
                                                  # they stack, below the lower breakpoint
# Streamlit's floating top bar holds its hamburger menu and its "Running" indicator. This app needs
# neither: it navigates with its own links and is reloaded from the browser. Hiding it is what
# releases the 60 px of top padding that exists only to clear it (Pauleen, 2026-11-26). Set this to
# False to put the bar back, at the cost of that much tracing height.
APP_HIDE_TOP_BAR = True

# ---- Page 2: the LVH agreement analysis (full width, below the two columns)
APP_LVH_HEADING = "LVH agreement analysis"
# The cardiologists' LVH call stands on its own, as the reference the three groups are compared with.
APP_LVH_REFERENCE_LABEL = "Cardiologist reference"
APP_LVH_REFERENCE_TEMPLATE = "LVH: {call}"
# The three groups beside it, each its own column:
#   (group label, [(row label, kind, key), ...])
# kind "criterion" : a guideline criterion, read from lvh_cohort.csv column "call_<key>"
#      "12sl"      : 12SL as exported, read from lvh_cohort.csv column "call_12SL"
#      "model"     : an LVH model, called from its stored score and its own stored threshold
# The criterion keys are the LVH_CRITERIA names from section 21 and the model keys are the
# APP_LVH_MODELS names, so a row cannot drift from the source it reports. The row labels add
# "(sex-specific)" where the threshold differs by sex.
APP_LVH_GROUPS = [
    ("Guideline criteria", [("Sokolow-Lyon", "criterion", "Sokolow-Lyon"),
                            ("R in aVL", "criterion", "R in aVL"),
                            ("Cornell (sex-specific)", "criterion", "Cornell voltage"),
                            ("Peguero-Lo Presti (sex-specific)", "criterion", "Peguero-Lo Presti")]),
    ("Commercial algorithm", [("12SL", "12sl", "call_12SL")]),
    ("Our LVH models", [("XGBoost", "model", "XGBoost LVH"),
                        ("CNN", "model", "CNN LVH")]),
]
APP_CRITERION_CALL_TEMPLATE = "call_{name}"       # lvh_cohort.csv column for a criterion (15 l.174)
APP_12SL_FIRED_TEMPLATE = "fired_{acronym}"       # lvh_cohort.csv column per fired criterion (15)
# The acronyms 12SL prints (LVH_12SL_CRITERIA) in the words the page shows. CORNPROD is 12SL's
# Cornell PRODUCT criterion, which is not the Cornell voltage row above it, so the names differ.
APP_12SL_FIRED_NAMES = {"RAVL": "R in aVL", "SOKOLYON": "Sokolow-Lyon",
                        "CORNPROD": "Cornell product", "ROMESTES": "Romhilt-Estes"}
APP_12SL_FIRED_NONE = "none"                      # shown when 12SL reported no criterion
APP_12SL_FIRED_LINE = "Fired: {fired}"            # its own grey line under the 12SL row

# ---- Page text
APP_TITLE = "PTB-XL case viewer"

# ---- The tracing
# Drawn from the 500 Hz record (records500, filename_hr). Both models were scored on the 100 Hz
# record (filename_lr), so the picture is a higher-resolution copy of the same ten seconds, not the
# array the CNN saw. No number on the page depends on which copy is drawn. Recorded in cases.txt.
APP_DISPLAY_RATE_HZ = 500
APP_DISPLAY_FILENAME_COLUMN = "filename_hr"       # column in ptbxl_database.csv
APP_DISPLAY_SECONDS = 10.0
APP_DISPLAY_SAMPLES = int(APP_DISPLAY_RATE_HZ * APP_DISPLAY_SECONDS)   # 5000; stop on any other shape
APP_SCORED_RATE_HZ = CNN_SAMPLING_RATE_HZ         # 100 Hz: the record both models were scored on

# Standard 3 by 4 layout: each column is one APP_COLUMN_SECONDS window of the same recording, so the
# four columns together run the full ten seconds, and the lead II rhythm strip repeats all ten.
APP_LEAD_ORDER = ["I", "II", "III", "aVR", "aVL", "aVF",
                  "V1", "V2", "V3", "V4", "V5", "V6"]
APP_LEAD_COLUMNS = [["I", "II", "III"],           # column 1: seconds 0.0 to 2.5
                    ["aVR", "aVL", "aVF"],        # column 2: seconds 2.5 to 5.0
                    ["V1", "V2", "V3"],           # column 3: seconds 5.0 to 7.5
                    ["V4", "V5", "V6"]]           # column 4: seconds 7.5 to 10.0
APP_COLUMN_SECONDS = 2.5
APP_RHYTHM_LEAD = "II"
APP_RHYTHM_SECONDS = APP_DISPLAY_SECONDS          # the rhythm strip shows the whole recording

# Standard ECG calibration. The tracing is laid out in millimetres and the figure size is derived
# from them, so its proportions are a true 25 mm/s by 10 mm/mV recording: the same gain for every
# lead and every case, so a deflection in one lead can be compared with a deflection in another.
# The browser scales the saved figure to the width of the left column, which scales both axes
# together, so the proportions hold although the printed size does not.
APP_PLOT_MM_PER_S = 25.0                          # paper speed, the clinical standard
APP_PLOT_MM_PER_MV = 10.0                         # gain, the clinical standard
APP_PLOT_MINOR_S = 0.04                           # 1 mm minor grid at 25 mm/s
APP_PLOT_MINOR_MV = 0.1                           # 1 mm minor grid at 10 mm/mV
APP_PLOT_MAJOR_S = 0.2                            # 5 mm major grid at 25 mm/s
APP_PLOT_MAJOR_MV = 0.5                           # 5 mm major grid at 10 mm/mV
# Row heights follow the content (Pauleen, 2026-11-26): each row is only as tall as the highest and
# lowest sample of its own leads, plus this margin above and below and this much more at the top for
# the lead label. No row has a fixed range, so nothing clips and no row overlaps its neighbour.
APP_PLOT_ROW_MARGIN_MM = 2.0
APP_PLOT_LABEL_ROOM_MM = 3.0
# Each row height is rounded up to a whole APP_PLOT_ROW_STEP_MM, so every row boundary lands on a
# grid line and no row gains more than that much empty grid (Pauleen, 2026-11-26: 1 mm, the minor
# square, rather than the 5 mm major square).
APP_PLOT_ROW_STEP_MM = 1.0
# Zero margin on all four sides: the grid runs to the edge of the image, so the tracing fills the
# width of the left column with no white border. The rhythm strip is the fourth band of the same
# continuous grid, as it is on printed ECG paper, so there is no white gap inside the figure either.
APP_PLOT_MARGIN_MM = {"left": 0.0, "right": 0.0, "top": 0.0, "bottom": 0.0}
APP_PLOT_LINE_WIDTH = 0.6
APP_PLOT_LINE_COLOUR = "#1A1A1A"                  # the trace, effectively black
APP_PLOT_GRID_COLOUR = "#E0A0A0"                  # major grid, the usual ECG paper pink
APP_PLOT_MINOR_COLOUR = "#F2D2D2"                 # minor grid, the same pink but fainter
APP_PLOT_LEAD_LABEL_SIZE = 7
# The gap between one lead and the next (Pauleen, 2026-11-26). Each lead is drawn as its own
# segment, so the end of lead I is never joined to the start of aVL; this inset makes that visible
# instead of leaving the segments touching. Half of it comes off each end of a lead's window, so at
# 25 mm/s a gap of 0.08 s is 2 mm of blank paper. It shortens what is DRAWN, by about 3 per cent of
# each lead: the recording, every score and every call are untouched, and the rhythm strip below is
# not inset at all, so the full ten seconds is still shown there. Set it to 0.0 for no gap.
APP_PLOT_LEAD_GAP_S = 0.08
APP_PLOT_DPI = 300                                # the saved tracing is scaled to the column width,
                                                  # so it is rendered larger than it is shown: at
                                                  # 300 it is 2953 px wide, sharp on a 1920 screen
APP_RHYTHM_LABEL = "II rhythm"
# The calibration note under the tracing. Built from the settings above so it cannot drift from them.
APP_TRACING_LABEL = (f"{APP_DISPLAY_RATE_HZ:.0f} Hz · {APP_PLOT_MM_PER_MV:.0f} mm/mV, "
                     f"{APP_PLOT_MM_PER_S:.0f} mm/s")

# ---- Palette (one theme for every case; Pauleen, 2026-11-26)
# White page, no lines, no borders, no boxes: the sections are separated by white space and by the
# small uppercase labels alone. Every text colour below reaches APP_MIN_CONTRAST on its own
# background and the question-mark icon reaches APP_MIN_CONTRAST_NON_TEXT, which is the right
# standard for a small control that is not text (WCAG 2.1: 1.4.3 for text, 1.4.11 for anything else).
# app/build_cases.py measures all of them and writes the ratios into app/cases.txt.
APP_FONT_STACK = '"IBM Plex Sans", "Segoe UI", Arial, sans-serif'   # local fonts only; none fetched
APP_PAGE_BG = "#FFFFFF"
APP_HEADING_COLOUR = "#9C4163"                    # headings and the reference values
APP_LABEL_COLOUR = "#AE5D7C"                      # the small uppercase labels and the back link
APP_TIP_ICON_COLOUR = "#C1839A"                   # the circled question mark
APP_TEXT_COLOUR = "#222222"                       # body text
APP_GREY_COLOUR = "#6B6F76"                       # supporting text: subtitle, captions, footnote
APP_AGREE_COLOUR = "#2E7D32"                      # green: the call agrees with the reference
APP_DISAGREE_COLOUR = "#C62828"                   # red: it disagrees
APP_TIP_BG = APP_TEXT_COLOUR                      # the tooltip bubble
APP_TIP_FG = "#FFFFFF"
APP_MIN_CONTRAST = 4.5                            # WCAG 2.1 AA, normal text (1.4.3)
APP_MIN_CONTRAST_NON_TEXT = 3.0                   # WCAG 2.1 AA, non-text contrast (1.4.11)

# The home page cards. The card tint is the one place on either page where text is not on white, so
# the two colours that sit on it are a shade darker than their equivalents elsewhere: on the hover
# tint the lighter shades fall to 3.63:1 and 4.04:1, below APP_MIN_CONTRAST (Pauleen, 2026-11-26).
APP_CARD_BG = "#FBF2F5"
APP_CARD_HOVER_BG = "#F5E1E9"
APP_CARD_RADIUS_PX = 12
APP_CARD_PADDING_PX = 14
APP_CASE_NUMBER_COLOUR = "#A24A6C"                # the 01 to 08 on the cards
APP_CARD_GREY_COLOUR = "#64676E"                  # the sex and age band line on the cards
APP_FOCUS_RING_COLOUR = APP_HEADING_COLOUR        # the keyboard focus ring on a card and a link

# The Home button: an outlined link, so it reads as a control rather than as running text
# (Pauleen, 2026-11-26). Its border is not text, so APP_MIN_CONTRAST_NON_TEXT is what applies to it.
APP_BACK_BORDER_COLOUR = APP_HEADING_COLOUR
APP_BACK_TEXT_COLOUR = APP_HEADING_COLOUR
APP_BACK_HOVER_BG = APP_CARD_BG
APP_BACK_RADIUS_PX = 8
APP_BACK_PADDING_PX = (6, 16)                     # top and bottom, then left and right

# Each LVH group is capped at this width, so the call sits beside its own label instead of being
# pushed to the far edge of the column (Pauleen, 2026-11-26).
APP_LVH_GROUP_MAX_PX = 260

# Type. Every size and weight the pages use, as (smallest px, largest px, weight), so none is
# written into the CSS. app/app.py turns each entry into a CSS clamp(): the text is the smallest
# size at APP_TYPE_FLUID_FROM_PX of window width and below, grows with the window, and stops at the
# largest size at APP_TYPE_FLUID_TO_PX and above (Pauleen, 2026-11-26). Where the two sizes are
# equal the text does not scale.
# The Streamlit rule for a paragraph inside a markdown block is more specific than a plain class
# selector, so app/app.py writes each of these rules with a matching prefix; without it Streamlit's
# own 16 px wins and every size below is ignored.
APP_TYPE_FLUID_FROM_PX = 700
APP_TYPE_FLUID_TO_PX = 1400
APP_TYPE = {
    "label": (11, 13, 500),             # the small uppercase labels and the column headings
    "home_kicker": (13, 14, 500),       # the home page kicker only, not the other labels
    "home_title": (28, 30, 600),
    "home_subtitle": (15, 15, 400),
    "card_number": (12, 14, 500),
    "card_name": (17, 20, 600),
    "card_who": (13, 15, 400),
    "back_button": (15, 15, 500),       # the outlined Home button
    "case_title": (28, 40, 600),
    "diagnosis_value": (20, 26, 600),
    "field_value": (15, 18, 600),       # the sex and age band values
    "heading": (18, 24, 600),           # the main analysis heading
    "lvh_heading": (18, 24, 600),
    "lvh_ref_label": (18, 24, 600),
    "lvh_ref_value": (28, 40, 600),
    "class_text": (15, 17, 600),        # the class names and every call
    "reference_value": (15, 17, 700),   # the cardiologists' call, bolder than the model calls
    "lvh_row": (15, 17, 400),
    "fired": (12, 14, 400),
    "caption": (12, 12, 400),
    "footnote": (12, 13, 400),
    "tooltip": (12, 12, 400),
    "tip_icon": (9, 9, 600),
}
APP_LABEL_TRACKING_EM = 0.12                      # letter-spacing of the small uppercase labels
APP_TIP_ICON_PX = 13                              # diameter of the circled question mark

# What app/build_cases.py measures, as (what it is, foreground, background).
APP_TEXT_COLOUR_CHECKS = [
    ("heading and reference values", APP_HEADING_COLOUR, APP_PAGE_BG),
    ("small uppercase labels", APP_LABEL_COLOUR, APP_PAGE_BG),
    ("body text", APP_TEXT_COLOUR, APP_PAGE_BG),
    ("supporting grey text", APP_GREY_COLOUR, APP_PAGE_BG),
    ("agrees with the reference", APP_AGREE_COLOUR, APP_PAGE_BG),
    ("disagrees with the reference", APP_DISAGREE_COLOUR, APP_PAGE_BG),
    ("tooltip text", APP_TIP_FG, APP_TIP_BG),
    # The card text, on the card and again on the colour the card takes while the pointer is on it.
    ("card case number", APP_CASE_NUMBER_COLOUR, APP_CARD_BG),
    ("card case number, hover", APP_CASE_NUMBER_COLOUR, APP_CARD_HOVER_BG),
    ("card case name", APP_HEADING_COLOUR, APP_CARD_BG),
    ("card case name, hover", APP_HEADING_COLOUR, APP_CARD_HOVER_BG),
    ("card sex and age band", APP_CARD_GREY_COLOUR, APP_CARD_BG),
    ("card sex and age band, hover", APP_CARD_GREY_COLOUR, APP_CARD_HOVER_BG),
    ("Home button text", APP_BACK_TEXT_COLOUR, APP_PAGE_BG),
    ("Home button text, hover", APP_BACK_TEXT_COLOUR, APP_BACK_HOVER_BG),
]
APP_NON_TEXT_COLOUR_CHECKS = [
    ("question-mark icon", APP_TIP_ICON_COLOUR, APP_PAGE_BG),
    ("keyboard focus ring on a card", APP_FOCUS_RING_COLOUR, APP_CARD_BG),
    ("Home button border", APP_BACK_BORDER_COLOUR, APP_PAGE_BG),
]

# ---- Tooltips
# All tooltip wording lives here so it can be edited in one place. The keys are the labels exactly as
# the page shows them, so a renamed label loses its tooltip loudly rather than silently showing the
# wrong one: the check below and app/app.py both stop if a key is missing.
# The four criterion tooltips were checked against the rule each criterion actually applies in
# LVH_CRITERIA (section 21), which 15_lvh_cohort.py l.174 uses as written: lead, per-sex threshold and
# ">" versus ">=" all match the wording below.
# The two LVH model rows share one sentence, written once here and used for both keys.
_APP_LVH_MODEL_TIP = ("Our models trained for LVH only. Yes when the score reaches that model's "
                      "cut-off.")
APP_TOOLTIPS = {
    "Original diagnosis": "Diagnosis recorded in the PTB-XL dataset.",
    "Five diagnostic classes":
        "Each model predicts all five classes at once. One ECG can have more than one.",
    "NORM": "Normal ECG.",
    "MI": "Myocardial infarction. Signs of a current or past heart attack.",
    "STTC": "ST/T change. Changes in the ST segment or T wave, with many possible causes, including "
            "reduced blood flow to the heart, electrolyte imbalances and drugs.",
    "CD": "Conduction disturbance. Abnormal spread of the heart's electrical signal, such as a "
          "bundle branch block.",
    "HYP": "Hypertrophy. Signs of an enlarged heart chamber, including LVH.",
    "LVH agreement analysis":
        "Whether each method's LVH call matches the cardiologist's on this ECG.",
    "Cardiologist reference":
        "The diagnosis from the PTB-XL cardiologists (up to two per ECG), used as the reference "
        "standard. LVH counts as yes at likelihood 50 or more.",
    "Sokolow-Lyon": "S in V1 plus R in V5 above 3.5 mV.",
    "R in aVL": "R wave in aVL of 1.1 mV or more.",
    "Cornell (sex-specific)":
        "R in aVL plus S in V3, above 2.8 mV in men and 2.0 mV in women.",
    "Peguero-Lo Presti (sex-specific)":
        "Deepest S in any lead plus S in V4, 2.8 mV or more in men and 2.3 mV or more in women.",
    "12SL": "GE Healthcare's commercial ECG interpretation program. 'Fired' lists the criteria it "
            "reported.",
    "XGBoost": _APP_LVH_MODEL_TIP,
    "CNN": _APP_LVH_MODEL_TIP,
}

# ---- Footnote
# Pauleen's wording, fixed (2026-11-25). The two LVH cut-offs are filled from the models'
# thresholds.csv at run time rather than typed, and APP_FOOTNOTE_EXPECTED is what those files must
# round to: app/app.py and app/build_cases.py stop if they do not, rather than printing a stale number.
APP_FOOTNOTE = (
    "Green: agrees with the cardiologist. Red: disagrees. Numbers are model scores, not "
    "probabilities. Each model's cut-off was set on the validation fold by the same rule "
    "(Youden's J), so the values differ (LVH: XGBoost {xgboost}, CNN {cnn}). The LVH models are "
    "separate models trained for LVH only; HYP in the main analysis also includes other "
    "hypertrophy. Cardiologist labels: any likelihood for the five classes, likelihood at least 50 "
    "for LVH. Sex-specific criteria use the patient's sex. Eight illustrative test-set cases, one "
    "drawn at random per age band, sex and LVH status. Research demonstration, not for clinical "
    "use. Data: PTB-XL and PTB-XL+ (CC BY 4.0)."
)
APP_FOOTNOTE_EXPECTED = {"XGBoost LVH": "0.40", "CNN LVH": "0.45"}

# ---- Where the screenshots of the finished pages go
# Checked by eye only and never committed (.gitignore: app/screenshots/). They show real patient
# tracings, so they stay on this machine like app/cases.csv.
APP_SCREENSHOT_DIR = APP_DIR / "screenshots"

# Stop if the app settings are not the supported design.
if APP_DATA_SOURCE != "local":
    raise ValueError("config.py: APP_DATA_SOURCE must be 'local'; 'physionet' is not implemented")
if APP_FOLD != TEST_FOLD:
    raise ValueError("config.py: APP_FOLD must be TEST_FOLD")
if len(APP_CELLS) != APP_N_CASES:
    raise ValueError(f"config.py: APP_CELLS has {len(APP_CELLS)} cells, expected {APP_N_CASES}")
if [n for n, _, _, _ in APP_CELLS] != list(range(1, APP_N_CASES + 1)):
    raise ValueError("config.py: APP_CELLS must be numbered 1 to APP_N_CASES in order")
if len({(b, v, s) for _, b, v, s in APP_CELLS}) != APP_N_CASES:
    raise ValueError("config.py: every APP_CELLS cell must be a different band, LVH and sex triple")
_app_bands = {label for label, _ in AGE_BANDS}
for _n, _band, _lvh, _sex in APP_CELLS:
    if _band not in _app_bands:
        raise ValueError(f"config.py: APP_CELLS case {_n} has an age band that is not in AGE_BANDS")
    if _lvh not in (0, 1):
        raise ValueError(f"config.py: APP_CELLS case {_n} LVH must be 0 or 1")
    if _sex not in SEX_CODING:
        raise ValueError(f"config.py: APP_CELLS case {_n} sex must be a SEX_CODING code")
if set(APP_AGE_BAND_DISPLAY) != _app_bands:
    raise ValueError("config.py: APP_AGE_BAND_DISPLAY must cover exactly the AGE_BANDS labels")
if set(APP_SEX_DISPLAY) != set(SEX_CODING):
    raise ValueError("config.py: APP_SEX_DISPLAY must cover exactly the SEX_CODING codes")
# The home page is a full APP_HOME_COLUMNS by n grid, so no row is left half empty.
if APP_N_CASES % APP_HOME_COLUMNS:
    raise ValueError("config.py: APP_N_CASES must divide evenly into APP_HOME_COLUMNS columns")
# The two shares of the home page's empty space are flex grow factors: zero or less is not one.
if APP_HOME_SPACE_ABOVE <= 0 or APP_HOME_SPACE_BELOW <= 0:
    raise ValueError("config.py: APP_HOME_SPACE_ABOVE and APP_HOME_SPACE_BELOW are shares of the "
                     "empty space and must both be above zero")
# Every piece of text on either page takes its size and weight from APP_TYPE, so a missing entry
# would silently leave that text at Streamlit's own size.
_app_type_needed = {
    "label", "home_kicker", "home_title", "home_subtitle", "card_number", "card_name", "card_who",
    "back_button",
    "case_title", "diagnosis_value", "field_value", "heading", "lvh_heading", "lvh_ref_label",
    "lvh_ref_value", "class_text", "reference_value", "lvh_row", "fired", "caption", "footnote",
    "tooltip", "tip_icon",
}
if set(APP_TYPE) != _app_type_needed:
    raise ValueError(f"config.py: APP_TYPE keys must be exactly {sorted(_app_type_needed)}")
for _name, _entry in APP_TYPE.items():
    if len(_entry) != 3 or not all(isinstance(_v, int) for _v in _entry):
        raise ValueError(f"config.py: APP_TYPE['{_name}'] must be "
                         "(smallest px, largest px, weight)")
    if _entry[0] > _entry[1]:
        raise ValueError(f"config.py: APP_TYPE['{_name}'] has a smallest size above its largest")
# The window widths the sizes scale between, and the two points where the layout changes.
if APP_TYPE_FLUID_FROM_PX >= APP_TYPE_FLUID_TO_PX:
    raise ValueError("config.py: APP_TYPE_FLUID_FROM_PX must be below APP_TYPE_FLUID_TO_PX")
if not APP_BREAKPOINT_SINGLE_PX < APP_BREAKPOINT_STACK_PX < APP_CONTENT_MAX_PX:
    raise ValueError("config.py: the breakpoints must rise from APP_BREAKPOINT_SINGLE_PX through "
                     "APP_BREAKPOINT_STACK_PX to APP_CONTENT_MAX_PX")
# The page can only be fitted to the window where the two columns are still side by side.
if APP_BREAKPOINT_FIT_PX <= APP_BREAKPOINT_STACK_PX:
    raise ValueError("config.py: APP_BREAKPOINT_FIT_PX must be above APP_BREAKPOINT_STACK_PX")
if APP_FIT_MIN_HEIGHT_PX < APP_PLOT_MIN_DISPLAY_PX:
    raise ValueError("config.py: APP_FIT_MIN_HEIGHT_PX is a window height in px and cannot be less "
                     "than APP_PLOT_MIN_DISPLAY_PX")
# The LVH analysis must name criteria that exist, and models that exist, or a row would show nothing.
_app_lvh_rows = [row for _, rows in APP_LVH_GROUPS for row in rows]
for _label, _kind, _key in _app_lvh_rows:
    if _kind == "criterion" and _key not in LVH_CRITERIA:
        raise ValueError(f"config.py: APP_LVH_GROUPS '{_label}' names a criterion not in LVH_CRITERIA")
    if _kind == "model" and _key not in {name for name, _ in APP_LVH_MODELS}:
        raise ValueError(f"config.py: APP_LVH_GROUPS '{_label}' names a model not in APP_LVH_MODELS")
    if _kind not in ("criterion", "12sl", "model"):
        raise ValueError(f"config.py: APP_LVH_GROUPS '{_label}' has an unknown kind '{_kind}'")
# Every LVH model must appear exactly once, or the page would drop a model without saying so.
if sorted(k for _, kind, k in _app_lvh_rows if kind == "model") != \
        sorted(name for name, _ in APP_LVH_MODELS):
    raise ValueError("config.py: APP_LVH_GROUPS must show each APP_LVH_MODELS model exactly once")
# app/app.py fills the model columns of the main analysis grid in APP_CLASS_MODELS order, so the last
# APP_LEFT_COLUMNS headings must be those model names: otherwise a column would carry the wrong name.
if APP_LEFT_COLUMNS[-len(APP_CLASS_MODELS):] != [name for name, _ in APP_CLASS_MODELS]:
    raise ValueError("config.py: the last APP_LEFT_COLUMNS headings must be the APP_CLASS_MODELS "
                     f"names, in order: {[name for name, _ in APP_CLASS_MODELS]}")
if not 0 < APP_CLASS_NAME_WIDTH_PCT < 100:
    raise ValueError("config.py: APP_CLASS_NAME_WIDTH_PCT is a share of the grid, 0 to 100")
# app/app.py writes the header gap as APP_HEADER_GAP_PX minus APP_BLOCK_GAP_PX, which the page
# column already provides, so a header gap smaller than the block gap cannot be honoured.
if APP_HEADER_GAP_PX < APP_BLOCK_GAP_PX:
    raise ValueError("config.py: APP_HEADER_GAP_PX must be at least APP_BLOCK_GAP_PX")
if APP_CAPTION_GAP_PX < 0:
    raise ValueError("config.py: APP_CAPTION_GAP_PX is a gap in px, 0 or more")
# The stacked tracing is capped inside the narrowest page the two columns ever stack on.
if not 0 < APP_PLOT_STACKED_MAX_PX <= APP_BREAKPOINT_STACK_PX:
    raise ValueError("config.py: APP_PLOT_STACKED_MAX_PX must be above zero and no wider than "
                     "APP_BREAKPOINT_STACK_PX")
if APP_STACKED_BLOCK_GAP_PX < 0:
    raise ValueError("config.py: APP_STACKED_BLOCK_GAP_PX is a gap in px, 0 or more")
if set(APP_12SL_FIRED_NAMES) != set(LVH_12SL_CRITERIA):
    raise ValueError("config.py: APP_12SL_FIRED_NAMES must cover exactly LVH_12SL_CRITERIA")
# Every label the page shows must have a tooltip, and no tooltip may be unused.
_app_tooltip_needed = ({APP_DIAGNOSIS_LABEL, APP_LEFT_HEADING, APP_LVH_HEADING,
                        APP_LVH_REFERENCE_LABEL} | set(OUTCOMES)
                       | {label for label, _, _ in _app_lvh_rows})
if set(APP_TOOLTIPS) != _app_tooltip_needed:
    raise ValueError("config.py: APP_TOOLTIPS keys must be exactly "
                     f"{sorted(_app_tooltip_needed)}; got {sorted(APP_TOOLTIPS)}")
# The footnote states the LVH likelihood cut-off in words, so the two must not drift apart.
if LVH_LABEL_MIN_LIKELIHOOD != 50:
    raise ValueError("config.py: APP_FOOTNOTE says 'likelihood at least 50', but "
                     f"LVH_LABEL_MIN_LIKELIHOOD is {LVH_LABEL_MIN_LIKELIHOOD}")
if set(APP_FOOTNOTE_EXPECTED) != {name for name, _ in APP_LVH_MODELS}:
    raise ValueError("config.py: APP_FOOTNOTE_EXPECTED must cover exactly the APP_LVH_MODELS names")
# Tracing checks: 12 distinct leads, laid out as 3 rows by 4 columns covering the whole recording.
if len(APP_LEAD_ORDER) != CNN_LEADS or len(set(APP_LEAD_ORDER)) != CNN_LEADS:
    raise ValueError(f"config.py: APP_LEAD_ORDER must be {CNN_LEADS} distinct leads")
if sorted(lead for column in APP_LEAD_COLUMNS for lead in column) != sorted(APP_LEAD_ORDER):
    raise ValueError("config.py: APP_LEAD_COLUMNS must hold exactly the APP_LEAD_ORDER leads")
if len({len(column) for column in APP_LEAD_COLUMNS}) != 1:
    raise ValueError("config.py: every APP_LEAD_COLUMNS column must hold the same number of leads")
if abs(len(APP_LEAD_COLUMNS) * APP_COLUMN_SECONDS - APP_DISPLAY_SECONDS) > 1e-9:
    raise ValueError("config.py: the APP_LEAD_COLUMNS columns must cover APP_DISPLAY_SECONDS exactly")
if APP_RHYTHM_LEAD not in APP_LEAD_ORDER:
    raise ValueError("config.py: APP_RHYTHM_LEAD must be one of APP_LEAD_ORDER")
if not 0.0 <= APP_PLOT_LEAD_GAP_S < APP_COLUMN_SECONDS:
    raise ValueError("config.py: APP_PLOT_LEAD_GAP_S is taken off one lead's own window, so it "
                     "must be between 0 and APP_COLUMN_SECONDS")
# A major square must be a whole number of minor squares, or the grid does not line up.
for _big, _small, _what in ((APP_PLOT_MAJOR_S, APP_PLOT_MINOR_S, "seconds"),
                            (APP_PLOT_MAJOR_MV, APP_PLOT_MINOR_MV, "mV")):
    if abs(round(_big / _small) - _big / _small) > 1e-9:
        raise ValueError(f"config.py: the major {_what} grid must be a multiple of the minor one")
# A row height is rounded up to a whole APP_PLOT_ROW_STEP_MM, so that step must itself be a whole
# number of minor squares; otherwise a row boundary would fall between two grid lines.
_app_row_steps = APP_PLOT_ROW_STEP_MM / (APP_PLOT_MINOR_MV * APP_PLOT_MM_PER_MV)
if abs(round(_app_row_steps) - _app_row_steps) > 1e-9 or _app_row_steps < 1:
    raise ValueError("config.py: APP_PLOT_ROW_STEP_MM must be a whole number of minor squares")
# Zero margin is what makes the tracing reach the edge of the image; a margin would print as a white
# border inside the left column, which this design does not have.
if any(value != 0.0 for value in APP_PLOT_MARGIN_MM.values()):
    raise ValueError("config.py: APP_PLOT_MARGIN_MM must be zero on all four sides, so the grid "
                     "runs to the edge of the image")
if APP_DISPLAY_RATE_HZ <= APP_SCORED_RATE_HZ:
    raise ValueError("config.py: APP_DISPLAY_RATE_HZ is the high-rate record; it must exceed "
                     "APP_SCORED_RATE_HZ, the rate the models were scored on")
# Every colour must be a full #rrggbb value, since app/build_cases.py measures them as one.
for _what, _fg, _bg in APP_TEXT_COLOUR_CHECKS + APP_NON_TEXT_COLOUR_CHECKS:
    for _colour in (_fg, _bg):
        if len(_colour) != 7 or not _colour.startswith("#"):
            raise ValueError(f"config.py: the {_what} colour '{_colour}' must be #rrggbb")


# ---------------------------------------------------------------- 23. Threshold metrics (Layer 2)
# Settings for scripts/22_threshold_metrics.py: sensitivity and specificity at the fold 9 Youden
# thresholds, with 95% intervals, overall and by sex and age band. Secondary, descriptive outcome
# (midterm Section IV-D). No model is retrained or rescored: the saved fold 10 predictions and the
# saved thresholds are read, and only the counting is redone inside the bootstrap.
# Source: Pauleen's brief and approval of 2026-11-26.

THRESH_FOLD = TEST_FOLD                        # fold 10, the reported fold, as in section 19
THRESH_OUTPUT_DIR = LAYER2_OUTPUT_DIR          # results/layer2/, beside the AUROC results
# Part A is all four Layer 1 models; parts B and C are the two Layer 2 models only (Pauleen's
# brief). Both lists are the existing ones, so a model cannot be named twice in two places.
THRESH_OVERALL_MODELS = BOOT_MODELS            # Baseline, LASSO, XGBoost, CNN (section 18)
THRESH_SUBGROUP_MODELS = LAYER2_MODELS         # XGBoost, CNN (section 19)
THRESH_MEASURES = ["sensitivity", "specificity"]
THRESH_COUNTS = ["TP", "FP", "TN", "FN"]       # order fixed here; the script indexes by it
THRESH_MACRO_LABEL = "macro"                   # as in layer2_sex.csv and metrics_fold10.csv
THRESH_OVERALL_LABEL = "all"                   # the stratum label of the overall rows

# The call rule, taken from the existing scripts so the point estimates reproduce exactly:
# a record is positive when its probability is at or above the threshold
# (03_run2_baseline.py l.233 to 238, the roc_curve convention).
THRESH_CALL_IS_GREATER_EQUAL = True
# The threshold itself is read from each model's thresholds.csv and never recomputed. Re-deriving
# it on fold 10, or inside a resample, would tune the operating point on the test fold.
THRESH_THRESHOLD_FILE = "thresholds.csv"
THRESH_THRESHOLD_COLUMN = "threshold"
THRESH_THRESHOLD_FOLD = VALIDATION_FOLD        # fold 9: where Youden's J set it (THRESHOLD_RULE)
THRESH_METRICS_FILE = f"metrics_fold{TEST_FOLD}.csv"   # the published values that check A must match

# Bootstrap: the saved resamples of 13, reused unchanged, so these intervals rest on exactly the
# same patient draws as the AUROC results in layer2_sex.csv and layer2_age.csv. No new draws.
THRESH_RESAMPLES = LAYER2_RESAMPLES            # results/bootstrap/resamples_fold10.npz
THRESH_N = BOOT_N                              # 10,000
THRESH_SEED = BOOT_SEED                        # 50, recorded only; the draws are not redrawn here
THRESH_CI = BOOT_CI                            # percentile (2.5, 97.5)
THRESH_SKIP_FLAG = BOOT_SKIP_FLAG              # flag the interval if more than this share is skipped
THRESH_SEX_GAP = LAYER2_SEX_GAP                # (1, 0): women minus men, as in layer2_sex_gap.csv
THRESH_AGE_BANDS = LAYER2_AGE_BANDS            # the four bands of section 6, in order

# Undefined cells. Sensitivity is TP / (TP + FN) and specificity is TN / (TN + FP), so each one
# fails for its own reason: sensitivity needs at least one positive in the cell, specificity at
# least one negative. They are therefore marked undefined independently and each carries its own
# n_skipped and flag (Pauleen's decision of 2026-11-26). The pooled rule used for AUROC and AUPRC
# in 13_bootstrap.py l.170 would discard a defined sensitivity whenever specificity happened to be
# undefined in the same resample.
THRESH_SKIP_INDEPENDENT = True
# Macro is the unweighted mean of the five classes, undefined if any class is undefined, as
# 13_bootstrap.py macro(). Its n_skipped is reported too, so it is visible how many of the 10,000
# resamples the macro interval rests on (Pauleen's addition of 2026-11-26).
THRESH_MACRO_REPORT_SKIPPED = True

# Implementation choices. The counts of a resample are obtained as a matrix product of the per
# patient draw multiplicities with a per patient count table, which is exact because a drawn
# patient contributes all of its ECGs once per draw. THRESH_VERIFY_DRAWS resamples are also
# recomputed the literal way, through 13_bootstrap.resample_rows, and the run stops if any count
# differs, so the shortcut is proved rather than assumed.
THRESH_CHUNK = 500                             # resamples per matrix product; memory only
THRESH_VERIFY_DRAWS = 25                       # resamples recomputed the slow way as a check
THRESH_KEEP_AWAKE_GRACE_MINUTES = BOOT_KEEP_AWAKE_GRACE_MINUTES   # 0, as in 13 and 14

# Outputs. The script stops if any of these already exists, so a finished result is never
# overwritten by a rerun.
THRESH_TARGETS = ["threshold_metrics_overall.csv", "threshold_metrics_overall.txt",
                  "threshold_metrics_sex.csv", "threshold_metrics_sex.txt",
                  "threshold_metrics_sex_gap.csv", "threshold_metrics_sex_gap.txt",
                  "threshold_metrics_age.csv", "threshold_metrics_age.txt",
                  "threshold_metrics_results.txt"]
THRESH_DESCRIPTIVE = ("Secondary, descriptive outcome (midterm Section IV-D): estimates with 95% "
                      "intervals, no significance testing.")

# Guards.
if THRESH_COUNTS != ["TP", "FP", "TN", "FN"]:
    raise ValueError("config.py: THRESH_COUNTS order is indexed by the script; do not reorder it")
if set(name for name, _ in THRESH_SUBGROUP_MODELS) > set(name for name, _ in THRESH_OVERALL_MODELS):
    raise ValueError("config.py: every THRESH_SUBGROUP_MODELS model must also be in "
                     "THRESH_OVERALL_MODELS, or part B would report a model part A does not")
if THRESH_RESAMPLES != LAYER2_RESAMPLES:
    raise ValueError("config.py: THRESH_RESAMPLES must be the resamples 14_layer2.py used, so the "
                     "intervals rest on the same draws as the AUROC results")
if tuple(THRESH_SEX_GAP) != tuple(LAYER2_SEX_GAP):
    raise ValueError("config.py: THRESH_SEX_GAP must match LAYER2_SEX_GAP (women minus men)")
if THRESH_MACRO_LABEL in OUTCOMES:
    raise ValueError("config.py: THRESH_MACRO_LABEL must not be one of the five superclasses")
if not 0 < THRESH_CHUNK <= THRESH_N:
    raise ValueError("config.py: THRESH_CHUNK must be between 1 and THRESH_N")
if not 0 < THRESH_VERIFY_DRAWS <= THRESH_N:
    raise ValueError("config.py: THRESH_VERIFY_DRAWS must be between 1 and THRESH_N")
if THRESH_OUTPUT_DIR != LAYER2_OUTPUT_DIR:
    raise ValueError("config.py: THRESH_OUTPUT_DIR must be the Layer 2 folder")


# ---------------------------------------------------------------- 24. Manuscript figure: LVH by sex
# Settings for scripts/23_fig_lvh_sex.py, the manuscript figure of missed LVH and false LVH calls
# in women and men across the seven methods. Read only on the results: every value plotted is a
# stored value, nothing is recomputed. Source: Pauleen's brief and approval of 2026-11-26.

FIG_LVH_SEX_DIR = FIGURES_DIR                   # results/figures/, beside the Layer 1 curves
FIG_LVH_SEX_STEM = "fig_lvh_sex"
FIG_LVH_SEX_TARGETS = [f"{FIG_LVH_SEX_STEM}{ext}" for ext in (".pdf", ".png", ".txt")]

# The two input tables and the rows taken from each.
FIG_LVH_SEX_SOURCE_SEX = LVH_OUTPUT_DIR / "lvh_agreement_sex.csv"
FIG_LVH_SEX_SOURCE_GAP = LVH_OUTPUT_DIR / "lvh_gaps.csv"
FIG_LVH_SEX_GAP_KIND = "sex gap"                # stratum_kind of the gap rows in lvh_gaps.csv
FIG_LVH_SEX_GAP_STRATUM = "female minus male"   # its stratum label; the direction of the gap
FIG_LVH_SEX_STRATA = {"women": "female", "men": "male"}   # display name -> stored stratum label

# The two panels, in order: the measure each one plots, its letter, its heading and its x axis.
# Panel (b) uses a shorter range because every false call proportion is small; both axis labels
# name their range so the difference cannot be missed.
FIG_LVH_SEX_PANELS = [
    {"measure": "fn_proportion", "letter": "a", "heading": "Missed LVH",
     "xlim": (0.0, 1.0), "xticks": [0.0, 0.25, 0.5, 0.75, 1.0],
     "xlabel": "Proportion of LVH cases missed (scale 0 to 1)"},
    {"measure": "fp_proportion", "letter": "b", "heading": "False LVH calls",
     "xlim": (0.0, 0.25), "xticks": [0.0, 0.05, 0.10, 0.15, 0.20, 0.25],
     "xlabel": "Proportion of non-LVH called LVH (scale 0 to 0.25)"},
]

# The y axis, top to bottom: a bold group heading, then its methods. The stored source name is on
# the left, the label printed in the figure on the right.
FIG_LVH_SEX_GROUPS = [
    ("Guideline criteria", [("Sokolow-Lyon", "Sokolow-Lyon"),
                            ("R in aVL", "R in aVL"),
                            ("Cornell voltage", "Cornell (sex-specific)"),
                            ("Peguero-Lo Presti", "Peguero-Lo Presti (sex-specific)")]),
    ("Commercial algorithm", [("12SL", "GE 12SL")]),
    ("Learned models", [("XGBoost", "XGBoost"), ("CNN", "CNN")]),
]
FIG_LVH_SEX_METHOD_INDENT = "   "               # printed before a method label, under its group

# How the two sexes are drawn. Shape and fill carry the distinction on their own, so the figure
# reads in black and white and for any colour vision; the colours are Okabe-Ito vermillion and
# blue, chosen in the brief because they are neither pink nor blue-for-boys.
FIG_LVH_SEX_STYLE = {
    "women": {"colour": "#D55E00", "marker": "o", "filled": True, "offset": 0.18},
    "men": {"colour": "#0072B2", "marker": "s", "filled": False, "offset": -0.18},
}
FIG_LVH_SEX_ORDER = ["women", "men"]            # legend and drawing order
# Lower centre of panel (a): the bottom rows there carry only small values, so the legend sits in
# empty space and keeps clear of the gap text column at the right edge.
FIG_LVH_SEX_LEGEND_LOC = "lower center"
FIG_LVH_SEX_JOIN_COLOUR = "#9E9E9E"             # the thin line joining a method's two points
FIG_LVH_SEX_JOIN_WIDTH = 0.5
FIG_LVH_SEX_MARKER_SIZE = 4.0                   # points
FIG_LVH_SEX_CAP_SIZE = 1.8                      # interval cap half length, points

# Page geometry for an IEEE two column paper: the figure spans the full text width.
FIG_LVH_SEX_WIDTH_IN = 7.16
FIG_LVH_SEX_HEIGHT_IN = 3.2
FIG_LVH_SEX_DPI = 600
# Four columns: panel (a), its gap text, panel (b), its gap text. The gap text has a column of its
# own so it can never sit on top of the data.
FIG_LVH_SEX_WIDTH_RATIOS = [2.25, 1.0, 1.75, 1.0]
FIG_LVH_SEX_MARGINS = {"left": 0.235, "right": 0.995, "top": 0.90, "bottom": 0.175}
FIG_LVH_SEX_WSPACE = 0.06

# Type and line weights, from the brief.
FIG_LVH_SEX_FONT = ["Arial", "Helvetica", "DejaVu Sans"]   # first one present is used
FIG_LVH_SEX_LABEL_PT = 8
FIG_LVH_SEX_GAP_PT = 7
FIG_LVH_SEX_LINE_PT = 0.75
# TrueType, not Type 3, so the PDF passes a publisher's font check.
FIG_LVH_SEX_PDF_FONTTYPE = 42

# Light vertical gridlines only, as the brief asks; no horizontal rules of any kind.
FIG_LVH_SEX_GRID_COLOUR = "#D9D9D9"
FIG_LVH_SEX_GRID_WIDTH = 0.5

# The gap text. A true minus sign (U+2212), not a hyphen, and "to" between the bounds so no dash
# appears anywhere. An interval that excludes zero is printed bold.
# Written as an escape, not as the character itself, so the line stays pure ASCII and cannot be
# mangled by a tool that re-encodes this file.
FIG_LVH_SEX_MINUS = "−"
FIG_LVH_SEX_GAP_DECIMALS = 2
FIG_LVH_SEX_GAP_HEADER = "Women minus men (95% CI)"
FIG_LVH_SEX_BOLD_EXCLUDES_ZERO = True

# The check: every plotted point and printed gap must equal the stored value at this many decimals.
FIG_LVH_SEX_CHECK_DECIMALS = 2

# Guards.
if set(FIG_LVH_SEX_ORDER) != set(FIG_LVH_SEX_STYLE) or set(FIG_LVH_SEX_ORDER) != set(FIG_LVH_SEX_STRATA):
    raise ValueError("config.py: FIG_LVH_SEX_ORDER, _STYLE and _STRATA must name the same two sexes")
if len(FIG_LVH_SEX_WIDTH_RATIOS) != 2 * len(FIG_LVH_SEX_PANELS):
    raise ValueError("config.py: FIG_LVH_SEX_WIDTH_RATIOS needs a panel column and a gap text "
                     "column for every panel")
_fig_sources = [s for _, methods in FIG_LVH_SEX_GROUPS for s, _ in methods]
if sorted(_fig_sources) != sorted(set(_fig_sources)):
    raise ValueError("config.py: FIG_LVH_SEX_GROUPS lists a source twice")
# The figure must show every source the agreement analysis compared: the four guideline criteria
# of LVH_CRITERIA, the 12SL algorithm and the two LVH models. A source added there and forgotten
# here would silently drop a method from the manuscript figure.
_fig_expected = list(LVH_CRITERIA) + ["12SL", "XGBoost", "CNN"]
if sorted(_fig_sources) != sorted(_fig_expected):
    raise ValueError(f"config.py: FIG_LVH_SEX_GROUPS lists {sorted(_fig_sources)}, but the "
                     f"agreement analysis compares {sorted(_fig_expected)}")
if FIG_LVH_SEX_DIR != FIGURES_DIR:
    raise ValueError("config.py: FIG_LVH_SEX_DIR must be the shared figures folder")
for _p in FIG_LVH_SEX_PANELS:
    if _p["xlim"][0] >= _p["xlim"][1]:
        raise ValueError(f"config.py: panel {_p['letter']} has an empty x range")
    if not (_p["xlim"][0] <= min(_p["xticks"]) and max(_p["xticks"]) <= _p["xlim"][1]):
        raise ValueError(f"config.py: panel {_p['letter']} has a tick outside its x range")

# ---------------------------------------------------------------- 25. Post hoc: baseline sex gap (24)
# Settings for scripts/24_layer2_baseline_sex_gap_posthoc.py: the sex gap of the Run 2 baseline
# (plain logistic regression on the four printout features, section 15) on fold 10, by exactly the
# Layer 2 method of section 19. POST HOC: this model was not part of the pre-specified Layer 2
# analysis (working doc, Layer 2 analysis, lists the selected classical model and the CNN only), so
# nothing here is primary and no multiplicity correction is applied. Nothing is retrained, fold 10
# is not re-evaluated and no resample is redrawn: the saved fold 10 predictions and the saved
# resamples of 13 are read as they are. Everything else (fold, sex coding, gap direction, resample
# file, interval, skip flag, classes) comes from sections 6, 18 and 19 and is not restated here.
# Source: Pauleen's brief and approval of 2026-12-03.

POSTHOC_BASELINE_MODEL = ("Baseline", BASELINE_OUTPUT_DIR)       # the Run 2 baseline of 03 (section 15); must be a Layer 1 model of section 18
POSTHOC_CHECK_MODEL = ("XGBoost", XGB_OUTPUT_DIR)                # recomputed by 24 as a built-in check before anything is written
POSTHOC_CHECK_SOURCE = LAYER2_OUTPUT_DIR / "layer2_sex_gap.csv"  # the stored gaps of 14 that the check must reproduce exactly
POSTHOC_OUTPUT_DIR = LAYER2_OUTPUT_DIR                           # results/layer2/, beside the pre-specified Layer 2 results
POSTHOC_SEX_CSV = "layer2_sex_baseline_posthoc.csv"              # same columns as layer2_sex.csv (written by the same function)
POSTHOC_GAP_CSV = "layer2_sex_gap_baseline_posthoc.csv"          # same columns as layer2_sex_gap.csv (written by the same function)
POSTHOC_RESULTS_TXT = "layer2_baseline_posthoc_results.txt"      # settings, checks and the printed tables, as in 13, 14 and 22
POSTHOC_PRIMARY = False                                          # post hoc: no row is primary, unlike LAYER2_PRIMARY in section 19 (Pauleen, 2026-12-03)
POSTHOC_STATUS = ("Post hoc, not pre-specified. This baseline sex gap was not part of the Layer 2 analysis plan. "
                  "It is descriptive: estimates with 95% intervals, no significance testing, no multiplicity "
                  "correction, and nothing in it is primary.")

# Stop if the post hoc settings are not the supported design.
if POSTHOC_BASELINE_MODEL not in BOOT_MODELS:
    raise ValueError("config.py: POSTHOC_BASELINE_MODEL must be a (name, folder) pair of BOOT_MODELS")
if POSTHOC_CHECK_MODEL not in LAYER2_MODELS:
    raise ValueError("config.py: POSTHOC_CHECK_MODEL must be a (name, folder) pair of LAYER2_MODELS, "
                     "so that its stored gaps can be reproduced")
if POSTHOC_BASELINE_MODEL in LAYER2_MODELS:
    raise ValueError("config.py: POSTHOC_BASELINE_MODEL is a pre-specified Layer 2 model; 14_layer2.py already "
                     "reports it and the post hoc run would duplicate it")
if POSTHOC_OUTPUT_DIR != LAYER2_OUTPUT_DIR:
    raise ValueError("config.py: POSTHOC_OUTPUT_DIR must be the Layer 2 folder")
if POSTHOC_CHECK_SOURCE.parent != LAYER2_OUTPUT_DIR:
    raise ValueError("config.py: POSTHOC_CHECK_SOURCE must be a file of the Layer 2 folder")
if POSTHOC_PRIMARY:
    raise ValueError("config.py: POSTHOC_PRIMARY must be False; a post hoc analysis has no primary outcome")
# The post hoc outputs sit in the same folder as the outputs of 14_layer2.py, so their names must be
# new ones. A repeated name would make 24 stop, or 14 refuse to rerun, depending on which ran first.
_posthoc_names = [POSTHOC_SEX_CSV, POSTHOC_GAP_CSV, POSTHOC_RESULTS_TXT]
_layer2_names = {"layer2_sex.csv", "layer2_sex_gap.csv", "layer2_age.csv", "layer2_results.txt"}
if len(set(_posthoc_names)) != len(_posthoc_names) or set(_posthoc_names) & _layer2_names:
    raise ValueError("config.py: the post hoc file names must be distinct and must not be outputs of 14_layer2.py")


# ---------------------------------------------------------------- 26. Layer 3 app v2 (step by step)
# The case viewer was rebuilt on 2026-12-03 (Pauleen) as a five step flow: the reader sees the ECG,
# guesses the diagnosis, then compares with the cardiologist and the two models one step at a time.
# The old two page app is kept at archive/app_v1/app.py and is not run.
#
# Section 20 is unchanged and still holds everything the two designs share: which ECGs the eight
# cases are, where the signal comes from, how a call is made (score >= that model's own fold 9
# threshold), the tracing, the tooltips, the LVH rows and the home page wording. Nothing from there
# is copied here, so a change there still reaches the app. Only what the new design adds is below.
# The section 20 settings that described the old two column page (APP_BREAKPOINT_*, APP_COLUMN_*,
# APP_CLASS_NAME_WIDTH_PCT, APP_HEADER_*, APP_PLOT_MIN_DISPLAY_PX and the rest of its layout) are no
# longer read by any script. They are left in place because sections 1 to 22 are frozen.
#
# The app stays read only: it reads app/cases.csv, app/case_shap.csv and the raw PTB-XL records.
# Nothing is refitted, no score is recomputed and no file under results/ is written.

# ---- The five steps
# (number, stepper label). The number is the session state value and the position in the bar.
APP2_STEPS = [(1, "ECG"), (2, "Your prediction"), (3, "Models"), (4, "Why"), (5, "LVH")]
APP2_FIRST_STEP = APP2_STEPS[0][0]
APP2_LAST_STEP = APP2_STEPS[-1][0]
APP2_STEP_STATE_KEY = "step"                      # st.session_state key holding the current step
APP2_PICKS_STATE_KEY = "picks"                    # the reader's quiz selections, a set of classes
APP2_SCORES_STATE_KEY = "show_scores"             # the Show scores toggle, off by default
# The primary button at the foot of each step. Step APP2_LAST_STEP returns to the home page.
APP2_NEXT_LABELS = {
    1: "Reveal diagnosis",
    2: "See model predictions",
    3: "What drove these predictions?",
    4: "See LVH agreement",
    5: "Back to home",
}

# ---- Navigation and the bar that is on every step
APP2_HOME_LABEL = APP_BACK_LABEL                  # "Home", the same word the old app used
APP2_BACK_LABEL = "Back"                          # disabled on APP2_FIRST_STEP, which has no back
APP2_CASE_COUNTER = "Case {n} of {total}"
# Shown on the home page and on every step. Pauleen's wording, fixed (2026-12-03).
APP2_DISCLAIMER = ("Course prototype for research and educational purposes. Not a medical device. "
                   "Not for clinical use.")
# The disclaimer is a footer pinned to the bottom of the window (position: fixed), so it stays on
# screen without scrolling on every page at 1920x1080 and 1366x768. The public release audit
# (audit/audit_public_2026-12-03.txt) found it scrolled off steps 1, 4 and 5 when it sat in the page
# flow, and the course spec asks for it "prominently and at all times" (Pauleen, 2026-12-03).
# White with a hairline and a shadow above it (APP2_FOOTER_BG, with the colours below), so it stands
# apart from the tinted page.
APP2_FOOTER_PADDING_PX = 10                       # above and below the disclaimer line
APP2_FOOTER_SHADOW = "0 -1px 4px rgba(0,0,0,0.06)"
# Space kept free under the page content so the last button is never behind the footer: the footer's
# height (two lines of disclaimer text at 1366 px wide, plus padding) and a margin.
APP2_FOOTER_CLEARANCE_PX = 80

# ---- Home page
# The kicker, the subtitle, the card number format and the sex/age band joiner come from section 20.
# The summary sits between the subtitle and the cards. It replaces the old note under the cards
# (APP2_HOME_INSTRUCTIONS), which said the same thing; the audit found the five classes were never
# explained anywhere in the app. Class names as in APP_TOOLTIPS (section 20). Pauleen's approved
# wording (2026-12-03).
APP2_HOME_SUMMARY = ("This app shows two machine learning models that read 12-lead ECGs from the "
                     "PTB-XL dataset and assign five diagnostic classes. One ECG can have more than "
                     "one class. For each case, you see the ECG, guess the cardiologist's diagnosis, "
                     "then compare it with the models. The classes are NORM (normal ECG), MI "
                     "(myocardial infarction), STTC (ST/T change), CD (conduction disturbance) and "
                     "HYP (hypertrophy).")

# The age bands as this viewer labels them. The first three are section 20's, so they cannot drift
# apart; the last is ">75" rather than "over 75" (Pauleen, 2026-12-03). AGE_BANDS itself is not
# touched: its labels are what every results CSV is keyed on.
APP2_AGE_BAND_DISPLAY = dict(APP_AGE_BAND_DISPLAY)
APP2_AGE_BAND_DISPLAY[AGE_BANDS[3][0]] = ">75"

# ---- Step 1: the ECG and the quiz
# The heading is APP_CASE_LABEL ("Case {n}") and the calibration note under the tracing is
# APP_TRACING_LABEL, both from section 20, so the tracing cannot be captioned with a stale number.
APP2_QUIZ_QUESTION = "What do you think the cardiologist diagnosed?"
APP2_QUIZ_HINT = "Select all that apply, then press Reveal."
# The five buttons are OUTCOMES in order, so the quiz cannot offer a class the models do not predict.

# ---- Step 2: the cardiologist's diagnosis
APP2_REVEAL_HEADING = "Cardiologist diagnosis"
# The five buttons show the cardiologist's diagnosis and nothing else (Pauleen, 2026-12-03): green
# for a class diagnosed, red for one not diagnosed, with no word under them. How the reader did is
# said once in the line below instead of being marked on each button, so the colours mean one thing
# only and cannot be read as a score.
APP2_REVEAL_LINE = ("The cardiologist diagnosed: {diagnosed}. You predicted {picks} and matched "
                    "{n} of {total}.")
APP2_PICKS_NONE = "nothing"                       # when the reader picked no class at all
APP2_PICKS_SEPARATOR = APP_DIAGNOSIS_SEPARATOR    # ", ", the separator the first viewer used

# ---- Step 3: what the two models predicted
APP2_MODELS_HEADING = "How did the models do?"
APP2_REFERENCE_ROW = "Cardiologist"               # the grey row the two model rows are coloured against
APP2_PILL_TEMPLATE = "{cls}: {call}"              # "MI: Yes"; the call words are APP_CALL_YES/NO
# The summary under the three rows. A model with no disagreement gets the first line; otherwise
# its misses and its false predictions are listed. When neither model disagrees anywhere, the
# last line is used on its own instead of two identical sentences.
APP2_SUMMARY_ALL_RIGHT = "{model} got all five right."
APP2_SUMMARY_MISSED = "{model} missed {classes}."
APP2_SUMMARY_FALSE = "{model} falsely predicted {classes}."
APP2_SUMMARY_BOTH_RIGHT = "Both models agreed with the cardiologist on all five classes."
# A mistake both models made in the same way is said once rather than twice (Pauleen, 2026-12-03):
# "Both learned models falsely predicted CD." instead of "XGBoost falsely predicted CD. CNN
# falsely predicted CD." The two kinds of mistake are collapsed separately, so a model that
# also erred on its own still gets its own sentence after the shared one.
APP2_SUMMARY_BOTH_MISSED = "Both learned models missed {classes}."
APP2_SUMMARY_BOTH_FALSE = "Both learned models falsely predicted {classes}."
# A model can predict both NORM and a disease class on the same ECG. The five heads are
# independent binary classifiers, each cut at its own fold 9 Youden's J threshold
# (THRESHOLD_RULE, section 10), and nothing in training or thresholding makes NORM exclusive
# of the other four. On fold 10 this happens for 228 of 2143 ECGs with XGBoost and 363 with
# the CNN, against 48 in the cardiologist labels themselves. The viewer shows both
# predictions as they are and says so underneath the row rather than suppressing either one
# (Pauleen, 2026-12-03).
APP2_NORMAL_CLASS = "NORM"                        # the class the other four contradict
APP2_CONTRADICTION_NOTE = ("This model predicted both NORM and a disease class. Multi-label "
                           "classifiers predict each class independently, so contradictions are "
                           "possible.")
APP2_LIST_JOINER = ", "                           # between all but the last name in a list
APP2_LIST_LAST_JOINER = " and "                   # before the last name

# ---- Step 4: what drove the two predictions
APP2_WHY_HEADING = "What drove these predictions?"
APP2_WHY_SUBHEAD = ('Top features for {cls} (the {status} class). Positive values push toward '
                    '"Yes," negative toward "No."')
APP2_WHY_DIAGNOSED = "diagnosed"
APP2_WHY_ABSENT = "absent"
APP2_WHY_NOTE = ("Agrees: the model's prediction matches the cardiologist's. "
                 "Disagrees: it does not.")
APP2_WHY_SECTION_TITLE = "{model} - {cls} ({verdict})"
# Each half names its own method, so the two are not read as the same kind of evidence
# (Pauleen, 2026-12-03). The XGBoost line sits under its title, where the CNN's does.
APP2_SHAP_FRAMING = ("SHAP analysis of the 12SL measurements. These are the features that "
                     "contributed most to this class.")
APP2_WHY_AGREES = "agrees"
APP2_WHY_DISAGREES = "disagrees"
# Which single class the step explains (Pauleen, 2026-12-03). Clinical severity order, most serious
# first; it is a reordering of OUTCOMES and is checked against it below. The rule, applied in this
# order: among the classes the cardiologist diagnosed, the highest priority one that a model got
# wrong; if both models were right on all of them, the highest priority diagnosed class. Every one of
# the eight cases has at least one diagnosed class, so the rule always lands on one.
APP2_WHY_CLASS_PRIORITY = ["MI", "STTC", "CD", "HYP", "NORM"]
APP2_WHY_TOP_N = 3                                # features (XGBoost) and leads (CNN) per model
APP2_WHY_VALUE_DECIMALS = 2
# Bar lengths are relative to the largest absolute value among the rows actually shown, so the
# longest bar always fills the track. SHAP values are log-odds and have no fixed range, so a fixed
# divisor would either clip every bar or leave them all stubs.
APP2_WHY_BAR_FULL_PCT = 100.0
APP2_WHY_BAR_MIN_PCT = 4.0                        # a near zero value still shows a sliver

# ---- Step 4: the CNN half
# The CNN has no 12SL features: it reads the waveform, so there is no feature level attribution for
# it and the XGBoost layout cannot simply be repeated. What exists is integrated gradients, saved per
# lead and per time sample by scripts/09_run2_cnn_attribution.py l.453, and only for the ECGs the
# cardiologist labelled positive for that class. So the CNN half shows the share of the absolute
# attribution carried by each lead, which is the measure that script already defines
# ("Lead share", 09 note), and says so rather than implying it is the same quantity as SHAP.
APP2_CNN_FRAMING = ("The CNN reads the raw wave signals. These are the leads that contributed "
                    "most to this class.")
APP2_CNN_LEAD_LABEL = "Lead {lead}"
APP2_CNN_LEAD_DESC = "share of the attribution"
APP2_CNN_SHARE_DECIMALS = 1                       # shown as a percentage
APP2_CNN_UNAVAILABLE = ("Integrated gradients were computed only for the ECGs the cardiologist "
                        "labelled {cls} (scripts/09_run2_cnn_attribution.py). This ECG is not one "
                        "of them, so there is nothing to show for the CNN on this class.")
APP2_IG_METHOD = "integrated_gradients"           # one of ATTR_METHODS; the signed map, not the abs one
APP2_IG_FILE = "attr_{method}_{cls}.npz"          # written by 09 l.453 in ATTR_OUTPUT_DIR
APP2_SHAP_FILE = "shap_values_{cls}.npz"          # written by 06 l.309 in SHAP_OUTPUT_DIR
APP2_IG_LEAD_ORDER = APP_LEAD_ORDER               # 09 saves maps in PTB-XL lead order (09 note)

# ---- Step 4: 12SL feature names in plain language
# PTB-XL+ 1.0.1 ships no feature dictionary on this machine, so the description is built from the
# name itself rather than guessed: every 12SL column is <wave>_<measure>_<lead>, with 24 names
# carrying a leading "Max". The three lookups below cover all N_FEATURES_DISTINCT names, which
# app/build_cases.py checks. The wording of the four BASELINE_FEATURES comes out as section 5
# already glosses them (config.py l.77 to l.80).
APP2_FEATURE_WAVES = {
    "P": "P-wave", "P+": "positive P-wave", "P-": "negative P-wave", "Pp": "P-wave second peak",
    "Q": "Q-wave", "R": "R-wave", "Rp": "R-wave second peak",
    "S": "S-wave", "Sp": "S-wave second peak",
    "T": "T-wave", "T+": "positive T-wave", "T-": "negative T-wave", "Tp": "T-wave second peak",
    "QRS": "QRS complex", "ST": "ST segment",
    "QT": "QT",                                   # with "Int" below this reads "QT interval"
    "RR": "RR interval", "HR": "Heart rate",
}
APP2_FEATURE_MEASURES = {
    "": "",                                       # HR__Global has no measure part: "Heart rate"
    "Amp": "amplitude", "AmpMax": "maximum amplitude", "AmpMin": "minimum amplitude",
    "AmpPP": "peak to peak amplitude", "OnsAmp": "amplitude at onset",
    "Area": "area", "AreaFull": "area, full wave",
    "Dur": "duration", "DurFull": "duration, full wave",
    "PeakTime": "peak time", "Balance": "balance", "Morph": "morphology",
    "Int": "interval", "IntBazett": "interval, Bazett-corrected",
    "IntFridericia": "interval, Fridericia-corrected",
    "IntFramingham": "interval, Framingham-corrected",
    "AxisFront": "frontal axis", "AxisFrontal": "frontal axis",
    "On": "onset", "Off": "offset", "Term": "terminal portion",
    "Count": "count", "Found": "detected", "Mean": "mean",
    # Amp18, Amp116 and AmpSpecial are 12SL amplitude variants whose definition is not in any
    # document on this machine, so the 12SL name is kept in the description instead of a guess.
    "Amp18": "amplitude (12SL Amp18)", "Amp116": "amplitude (12SL Amp116)",
    "AmpSpecial": "amplitude (12SL AmpSpecial)",
}
APP2_FEATURE_MAX_PREFIX = "Max"                   # Max_R_Amp_I: "largest R-wave amplitude, lead I"
APP2_FEATURE_MAX_WORD = "largest"
APP2_FEATURE_GLOBAL = "Global"                    # no lead clause for a whole-recording measure
APP2_FEATURE_LEAD_CLAUSE = ", lead {lead}"

# ---- Step 4: where the precomputed top features and lead shares are kept
# app/build_cases.py reads the SHAP and attribution archives once and writes only the rows the eight
# cases need, so the app never opens the 25 MB of per-ECG SHAP archives. Per-ECG, never committed
# (.gitignore: app/case_shap.csv).
APP2_CASE_SHAP_CSV = APP_DIR / "case_shap.csv"
APP2_CASE_SHAP_TXT = APP_DIR / "case_shap.txt"    # counts and settings only, committable
# Its columns. "source" is "xgboost_shap" or "cnn_ig_lead_share"; "name" is the feature or the lead;
# "value" is the SHAP value in log-odds or the lead share as a fraction of 1.
APP2_CASE_SHAP_COLUMNS = ["case_number", "class", "source", "rank", "name", "description", "value"]
APP2_SHAP_SOURCE = "xgboost_shap"
APP2_IG_SOURCE = "cnn_ig_lead_share"

# ---- Step 5: the LVH agreement analysis
APP2_LVH_HEADING = APP_LVH_HEADING                # "LVH agreement analysis"
APP2_LVH_REF_TEMPLATE = "Cardiologist: {call}"    # not "LVH: Yes", which read as a question
APP2_LVH_YES = "LVH"
APP2_LVH_NO = "No LVH"
APP2_LVH_SUBHEAD = "Does each method agree with the cardiologist?"
APP2_AGREE_WORD = "Agrees"
APP2_DISAGREE_WORD = "Disagrees"
# The rows are APP_LVH_GROUPS (section 20), so a row cannot drift from the source it reports. There
# the sex-specific criteria carry the fact in the label; here it is a tag beside the name instead, so
# the suffix is stripped and the tag is set from it rather than from a second hand written list.
APP2_SEX_SPECIFIC_SUFFIX = " (sex-specific)"
APP2_SEX_SPECIFIC_TAG = "sex-specific"
# The summary under the rows. The first is used when the cardiologist called LVH and every guideline
# criterion and 12SL disagreed while both models agreed, which is the pattern the study reports; the
# others state the counts.
APP2_LVH_SUMMARY_SPECIAL = ("All four guideline criteria and 12SL disagreed with the cardiologist "
                            "on this LVH. Both learned models agreed. Cornell and Peguero-Lo Presti "
                            "use sex-specific thresholds (lower for women) and still disagreed.")
APP2_LVH_SUMMARY_POS = ("{bad} of {total} guideline criteria disagreed. "
                        "{good} of {models} learned models agreed.")
APP2_LVH_SUMMARY_NEG_ALL = "No LVH on this ECG. All methods agreed."
APP2_LVH_SUMMARY_NEG_SOME = "No LVH on this ECG. {bad} of {total} methods disagreed."
# The footnote under step 5. Pauleen's wording, fixed (2026-12-03). It differs from APP_FOOTNOTE
# (section 20) only in naming the two pill words and in dropping the research-use sentence, which is
# now the disclaimer on every step. The two cut-offs are filled from the models' own thresholds.csv
# at run time and checked against APP_FOOTNOTE_EXPECTED, so a stale number cannot be printed.
APP2_FOOTNOTE = (
    "Green (Agrees): this criteria's score matches the cardiologist. Red (Disagrees): it does not. "
    "Numbers are model scores, not probabilities. Each model's cut-off was set on the validation "
    "fold by the same rule (Youden's J), so the values differ (LVH: XGBoost {xgboost}, CNN {cnn}). "
    "The LVH models are separate models trained for LVH only; HYP in the main analysis also "
    "includes other hypertrophy. Cardiologist labels: any likelihood for the five classes, "
    "likelihood at least 50 for LVH. Sex-specific criteria use the patient's sex. Eight "
    "illustrative test-set cases, one drawn at random per age band, sex and LVH status. "
    "Data: PTB-XL and PTB-XL+ (CC BY 4.0)."
)

# ---- Palette (Pauleen, 2026-12-03: the prototype's colours, app/proto/interactive_v2.html)
# White cards on a tinted page, which is what makes one step read as one block. Every text colour is
# measured against the background it actually sits on by app/build_cases.py, which writes the ratios
# into app/case_shap.txt; APP_MIN_CONTRAST and APP_MIN_CONTRAST_NON_TEXT (section 20) are the bar.
APP2_PAGE_BG = "#F5F0F2"
APP2_CARD_BG = "#FFFFFF"
APP2_ACCENT = "#9C4163"                           # headings, buttons, the active step
# The prototype's light accent is #B0607E, which reaches only 4.36:1 on white and 3.86:1 on the page
# tint, below APP_MIN_CONTRAST. Darkened along the same hue until it passes on both (5.19:1 and
# 4.61:1) so the small labels, the disclaimer, the done steps and the card numbers are readable
# (Pauleen, 2026-12-03).
APP2_ACCENT_LIGHT = "#A55271"                     # small labels, the done steps, the card accent
APP2_ACCENT_BG = "#FBF2F5"                        # hover and the selected quiz button
APP2_ACCENT_DARK = "#843656"                      # the primary button while the pointer is on it
APP2_GREEN = APP_AGREE_COLOUR                     # #2E7D32
APP2_RED = APP_DISAGREE_COLOUR                    # #C62828
APP2_GREY = APP_GREY_COLOUR                       # #6B6F76
APP2_TEXT = APP_TEXT_COLOUR                       # #222222
APP2_GREEN_BG = "#E8F5E9"
APP2_RED_BG = "#FFEBEE"
APP2_NEUTRAL_BG = "#FAFAFA"                       # the compare rows and the LVH rows
APP2_NEUTRAL_PILL_BG = "#F5F5F5"                  # the cardiologist pills, which take no side
APP2_NEUTRAL_PILL_FG = "#666666"
APP2_PANEL_BG = "#F7F4F5"                         # the explanation box, the footnote
APP2_FOOTER_BG = APP2_CARD_BG                     # the pinned disclaimer footer: white on the tint
APP2_TRACK_BG = "#F0ECED"                         # the bar track behind a SHAP or lead share bar
# A negative SHAP value, pushing toward "No". The prototype's #BBBBBB reaches 1.64:1 against the
# track behind it; this bar is a graphical object that carries meaning, so WCAG 2.1 1.4.11 applies
# and it is darkened to 3.10:1 (Pauleen, 2026-12-03). Its sign is also printed beside it, so colour
# is not the only way to read it.
APP2_BAR_NEG = "#808080"
APP2_BORDER = "#E0D5D9"                           # the unselected quiz button and the stepper line
APP2_STEP_FUTURE = "#CCCCCC"                      # a step not reached yet
APP2_STEP_FUTURE_BG = "#EDE5E8"
APP2_TAG_BG = "#F3E4EA"                           # the sex-specific tag
APP2_TAG_FG = APP2_ACCENT
APP2_ECG_BORDER = "#E8E0E3"                       # the hairline around the tracing
APP2_SHADOW = "0 1px 4px rgba(0,0,0,0.06)"        # under a card
APP2_CARD_SHADOW_HOVER = "0 2px 8px rgba(156,65,99,0.12)"

# What app/build_cases.py measures, as (what it is, foreground, background), the same form as
# section 20's lists. Every piece of text is checked against the background it actually sits on,
# which on this design is a white card, the page tint, a row, a pill or a panel, not one page colour.
APP2_TEXT_COLOUR_CHECKS = [
    ("heading on a card", APP2_ACCENT, APP2_CARD_BG),
    ("heading on the page", APP2_ACCENT, APP2_PAGE_BG),
    ("small label on a card", APP2_ACCENT_LIGHT, APP2_CARD_BG),
    ("disclaimer in the footer", APP2_ACCENT_LIGHT, APP2_FOOTER_BG),
    ("done step number", "#FFFFFF", APP2_ACCENT_LIGHT),
    ("active step number", "#FFFFFF", APP2_ACCENT),
    ("primary button text", "#FFFFFF", APP2_ACCENT),
    ("body text on a card", APP2_TEXT, APP2_CARD_BG),
    ("supporting grey on a card", APP2_GREY, APP2_CARD_BG),
    ("supporting grey on a row", APP2_GREY, APP2_NEUTRAL_BG),
    ("supporting grey in a panel", APP2_GREY, APP2_PANEL_BG),
    ("agrees pill", APP2_GREEN, APP2_GREEN_BG),
    ("disagrees pill", APP2_RED, APP2_RED_BG),
    ("agrees row name", APP2_GREEN, APP2_NEUTRAL_BG),
    ("cardiologist pill", APP2_NEUTRAL_PILL_FG, APP2_NEUTRAL_PILL_BG),
    ("sex-specific tag", APP2_TAG_FG, APP2_TAG_BG),
    ("selected quiz button", APP2_ACCENT, APP2_ACCENT_BG),
    ("home card number", APP2_ACCENT_LIGHT, APP2_CARD_BG),
    ("home card name", APP2_ACCENT, APP2_CARD_BG),
    ("home card profile", APP2_GREY, APP2_CARD_BG),
    ("home card profile, hover", APP2_GREY, APP2_ACCENT_BG),
]
APP2_NON_TEXT_COLOUR_CHECKS = [
    ("selected quiz border", APP2_ACCENT, APP2_CARD_BG),
    ("positive bar on its track", APP2_ACCENT, APP2_TRACK_BG),
    ("negative bar on its track", APP2_BAR_NEG, APP2_TRACK_BG),
    ("Home button border", APP2_ACCENT, APP2_PAGE_BG),
]
# Not checked, with the reason (Pauleen, 2026-12-03). WCAG 2.1 1.4.3 has no contrast requirement for
# text that is part of an inactive interface component, which is what a step not yet reached is, and
# 1.4.11 covers graphics needed to understand the content, which a hairline or an empty bar track is
# not: the quiz button is identified by its own text and its selected state is the filled border
# above, which is checked.
APP2_CONTRAST_EXEMPT = [
    ("future step label and number", APP2_STEP_FUTURE, "inactive interface component (1.4.3)"),
    ("unselected quiz border", APP2_BORDER, "decorative; the selected state is checked (1.4.11)"),
    ("stepper line", APP2_BORDER, "decorative (1.4.11)"),
    ("bar track", APP2_TRACK_BG, "decorative; the bar on it is checked (1.4.11)"),
    ("tracing border", APP2_ECG_BORDER, "decorative (1.4.11)"),
]

# ---- Type. (px, weight) for every piece of text, as the prototype sets them. Unlike section 20's
# APP_TYPE these do not scale with the window: the page is a fixed width centred column, so there is
# nothing for the text to scale against.
APP2_TYPE = {
    "nav_button": (13, 600),
    "case_counter": (12, 400),
    "stepper": (11, 600),
    "stepper_num": (10, 700),
    "home_kicker": (14, 700),
    "home_title": (30, 700),
    "home_subtitle": (14, 400),
    "home_summary": (13, 400),
    "card_number": (12, 600),
    "card_name": (17, 700),
    "card_info": (13, 400),
    "case_title": (26, 700),
    "patient_label": (10, 600),
    "patient_value": (15, 600),
    "caption": (11, 400),
    "question": (16, 600),
    "hint": (13, 400),
    "quiz": (14, 600),
    "step_heading": (18, 600),
    "summary": (13, 400),
    "match": (14, 400),
    "row_label": (14, 600),
    "pill": (12, 600),
    "pill_score": (10, 400),
    "toggle": (12, 400),
    "shap_title": (14, 600),
    "shap_label": (13, 500),
    "shap_desc": (10, 400),
    "shap_value": (11, 400),
    "lvh_reference": (26, 700),
    "section_label": (11, 600),
    "tag": (10, 500),
    "footnote": (11, 400),
    "disclaimer": (12, 600),
    "button_primary": (15, 600),
    "note": (12, 400),
}

# ---- Layout, in px, as the prototype lays it out
APP2_MAX_WIDTH_PX = 800                           # the centred column every step sits in
APP2_HOME_MAX_WIDTH_PX = 700                      # the home card, narrower than a step
APP2_PAGE_PADDING_PX = (20, 24)                   # top and bottom, then left and right
APP2_CARD_RADIUS_PX = 16
APP2_CARD_PADDING_PX = (28, 32)
APP2_NAV_GAP_PX = 20                              # under the Home/Back row
APP2_STEPPER_GAP_PX = 24                          # under the stepper
APP2_STEPPER_CIRCLE_PX = 22
APP2_STEPPER_LINE_PX = 20
APP2_BLOCK_GAP_PX = 10                            # between two rows of the same list
APP2_ROW_NOTE_GAP_PX = 4                          # between a step 3 row and the note under it
APP2_QUIZ_GAP_PX = 10
APP2_ROW_RADIUS_PX = 10
APP2_PILL_RADIUS_PX = 6
APP2_TRACK_HEIGHT_PX = 16
APP2_TRACK_RADIUS_PX = 4
# The feature name and its plain-language description share this column. Wider than the
# prototype's 130, because the real 12SL descriptions are longer than its examples and wrapped
# to three lines at that width.
APP2_SHAP_LABEL_WIDTH_PX = 170
APP2_SHAP_VALUE_WIDTH_PX = 44
APP2_ROW_LABEL_WIDTH_PX = 110                     # the Cardiologist/XGBoost/CNN column on step 3
APP2_HOME_CARD_BORDER_PX = 4                      # the left accent on a case card
APP2_ECG_RADIUS_PX = 10

# Stop if the app v2 settings are not a design app/app.py can draw.
_app2_numbers = [n for n, _ in APP2_STEPS]
if _app2_numbers != list(range(1, len(APP2_STEPS) + 1)):
    raise ValueError("config.py: APP2_STEPS must be numbered 1 to the number of steps, in order")
if set(APP2_NEXT_LABELS) != set(_app2_numbers):
    raise ValueError("config.py: APP2_NEXT_LABELS must have one label for every APP2_STEPS step")
for _field in ("{diagnosed}", "{picks}", "{n}", "{total}"):
    if _field not in APP2_REVEAL_LINE:
        raise ValueError(f"config.py: APP2_REVEAL_LINE must hold the {_field} placeholder")
if set(APP2_AGE_BAND_DISPLAY) != {label for label, _ in AGE_BANDS}:
    raise ValueError("config.py: APP2_AGE_BAND_DISPLAY must have a label for every AGE_BANDS band")
if sorted(APP2_WHY_CLASS_PRIORITY) != sorted(OUTCOMES):
    raise ValueError("config.py: APP2_WHY_CLASS_PRIORITY must be a reordering of OUTCOMES")
if APP2_NORMAL_CLASS not in OUTCOMES:
    raise ValueError(f"config.py: APP2_NORMAL_CLASS must be one of OUTCOMES ({OUTCOMES})")
if not 1 <= APP2_WHY_TOP_N <= SHAP_TOP_N:
    raise ValueError(f"config.py: APP2_WHY_TOP_N must be 1 to SHAP_TOP_N ({SHAP_TOP_N})")
if APP2_IG_METHOD not in ATTR_METHODS:
    raise ValueError(f"config.py: APP2_IG_METHOD must be one of ATTR_METHODS ({ATTR_METHODS})")
if list(APP2_IG_LEAD_ORDER) != list(LVH_LEADS):
    raise ValueError("config.py: APP2_IG_LEAD_ORDER must be the PTB-XL lead order, as 09 saved it")
if APP2_CASE_SHAP_CSV.parent != APP_DIR or APP2_CASE_SHAP_TXT.parent != APP_DIR:
    raise ValueError("config.py: the app v2 case files must sit in APP_DIR")
if APP2_CASE_SHAP_CSV == APP_CASES_CSV or APP2_CASE_SHAP_TXT == APP_CASES_TXT:
    raise ValueError("config.py: the app v2 case files must not overwrite the cases file")
if APP2_CASE_SHAP_COLUMNS[0] != "case_number" or "value" not in APP2_CASE_SHAP_COLUMNS:
    raise ValueError("config.py: APP2_CASE_SHAP_COLUMNS must start at case_number and hold value")
for _field in ("{xgboost}", "{cnn}"):
    if _field not in APP2_FOOTNOTE:
        raise ValueError(f"config.py: APP2_FOOTNOTE must hold the {_field} placeholder")
# Every criterion that names itself sex-specific must be one the LVH criteria actually treat that
# way, so the tag cannot appear beside a criterion with one threshold for both sexes.
_app2_tagged_keys = {key for _, rows in APP_LVH_GROUPS for label, kind, key in rows
                     if kind == "criterion" and label.endswith(APP2_SEX_SPECIFIC_SUFFIX)}
_app2_sex_specific = {name for name, rule in LVH_CRITERIA.items()
                      if len(set(rule["threshold"].values())) > 1}
if _app2_tagged_keys != _app2_sex_specific:
    raise ValueError("config.py: the rows tagged sex-specific must be exactly the LVH criteria "
                     "whose threshold differs between the sexes")
# Every type key app/app.py asks for, so a missing size is caught here and not as silent 16 px text.
_app2_type_needed = {
    "nav_button", "case_counter", "stepper", "stepper_num", "home_kicker", "home_title",
    "home_subtitle", "home_summary", "card_number", "card_name", "card_info", "case_title",
    "patient_label", "patient_value", "caption", "question", "hint", "quiz",
    "step_heading", "summary", "match", "row_label", "pill", "pill_score", "toggle", "shap_title",
    "shap_label", "shap_desc", "shap_value", "lvh_reference", "section_label", "tag", "footnote",
    "disclaimer", "button_primary", "note",
}
if not _app2_type_needed <= set(APP2_TYPE):
    raise ValueError(f"config.py: APP2_TYPE is missing {sorted(_app2_type_needed - set(APP2_TYPE))}")
for _name, _entry in APP2_TYPE.items():
    if len(_entry) != 2 or not 8 <= _entry[0] <= 60 or not 100 <= _entry[1] <= 900:
        raise ValueError(f"config.py: APP2_TYPE['{_name}'] must be (px 8 to 60, weight 100 to 900)")
# The wave and measure lookups must cover every model input, or a feature could reach step 4 with no
# description. Checked here rather than in the app, so it fails at import and not in front of a reader.
_app2_waves, _app2_measures = set(), set()
for _name in FEATURES_DISTINCT:
    _bits = _name.split("_")
    if _bits[0] == APP2_FEATURE_MAX_PREFIX:
        _bits = _bits[1:]
    if len(_bits) != 3:
        raise ValueError(f"config.py: 12SL name '{_name}' is not <wave>_<measure>_<lead>")
    _app2_waves.add(_bits[0])
    _app2_measures.add(_bits[1])
if not _app2_waves <= set(APP2_FEATURE_WAVES):
    raise ValueError(f"config.py: APP2_FEATURE_WAVES is missing "
                     f"{sorted(_app2_waves - set(APP2_FEATURE_WAVES))}")
if not _app2_measures <= set(APP2_FEATURE_MEASURES):
    raise ValueError(f"config.py: APP2_FEATURE_MEASURES is missing "
                     f"{sorted(_app2_measures - set(APP2_FEATURE_MEASURES))}")

# ---------------------------------------------------------------- 27. Post hoc: XGBoost vs CNN on fold 10 (25)
# Settings for scripts/25_xgb_vs_cnn_fold10_posthoc.py: the paired AUROC difference between the two
# Layer 2 models on fold 10, macro and per class, with a 95% percentile interval and a bootstrap
# p-value. POST HOC: the Layer 2 plan compares each model across sexes, not the two models with each
# other, so this comparison was not pre-specified. Nothing is retrained, fold 10 is not re-evaluated
# and no resample is redrawn: the saved predictions and the saved resamples of 13 are read as they
# are. The difference is paired, that is both models are scored inside the same resample.
# Source: Pauleen's brief and approval of 2026-12-03.

PAIRED_MODELS = LAYER2_MODELS          # [("XGBoost", ...), ("CNN", ...)] from section 19; the list order sets the direction of the difference: first minus second
PAIRED_FOLD = TEST_FOLD                # fold 10, the reported fold (section 19)
PAIRED_METRIC = "AUROC"                # the compared metric; AUPRC is still checked against metrics_fold10.csv, but not compared
PAIRED_RESAMPLES = LAYER2_RESAMPLES    # results/bootstrap/resamples_fold10.npz from 13 (section 18); no new draws
PAIRED_P_TAILS = 2                     # two-sided: twice the smaller tail share (Pauleen's rule, 2026-12-03)
PAIRED_OF_INTEREST = "macro"           # the macro row is the comparison of interest; the per-class rows are descriptive
PAIRED_OUTPUT_DIR = BOOT_OUTPUT_DIR    # results/bootstrap/, beside the resamples the comparison rests on
PAIRED_CSV = "xgb_vs_cnn_fold10_posthoc.csv"
PAIRED_RESULTS_TXT = "xgb_vs_cnn_fold10_posthoc_results.txt"
PAIRED_STATUS = ("Post hoc, not pre-specified. This model to model comparison was not part of the analysis plan. "
                 "It is descriptive: estimates with 95% intervals and no multiplicity correction. The macro row is "
                 "the comparison of interest; the five per-class rows are descriptive.")
# The p-value rule, written out once here so the script, the note and the log all say the same thing.
PAIRED_P_RULE = ("Two-sided bootstrap p-value: 2 x the smaller of the share of resampled differences at or below 0 "
                 "and the share at or above 0, over the resamples where the difference is defined. A difference of "
                 "exactly 0 counts in both tails, the conservative choice, so the value is capped at 1. With N "
                 "defined resamples the smallest value this rule can produce is 2 / N (0.0002 at 10,000): a row "
                 "where one tail is empty is marked p_at_floor = True and its p_value means at or below 0.0002, "
                 "not zero. This p-value is a bootstrap p-value from the percentile distribution of the paired "
                 "difference (interval inversion), not a null-centred test; it agrees with the 95% interval by "
                 "construction. The 95% interval is the primary summary.")

# Stop if the paired comparison settings are not the supported design.
if len(PAIRED_MODELS) != 2:
    raise ValueError("config.py: PAIRED_MODELS must be exactly two (name, folder) pairs")
if not set(PAIRED_MODELS) <= set(LAYER2_MODELS):
    raise ValueError("config.py: PAIRED_MODELS must be (name, folder) pairs of LAYER2_MODELS")
if PAIRED_MODELS[0][0] == PAIRED_MODELS[1][0]:
    raise ValueError("config.py: PAIRED_MODELS must name two different models")
if PAIRED_FOLD != TEST_FOLD:
    raise ValueError("config.py: PAIRED_FOLD must be TEST_FOLD")
if PAIRED_RESAMPLES != LAYER2_RESAMPLES:
    raise ValueError("config.py: PAIRED_RESAMPLES must be the shared fold 10 resamples of section 19")
if PAIRED_OUTPUT_DIR != BOOT_OUTPUT_DIR:
    raise ValueError("config.py: PAIRED_OUTPUT_DIR must be the bootstrap folder")
if PAIRED_METRIC != "AUROC":
    raise ValueError("config.py: PAIRED_METRIC must be AUROC; the brief compares AUROC only")
if PAIRED_P_TAILS != 2:
    raise ValueError("config.py: PAIRED_P_TAILS must be 2; the p-value rule is two-sided")
if PAIRED_OF_INTEREST != "macro":
    raise ValueError("config.py: PAIRED_OF_INTEREST must be macro")
# The outputs sit in the bootstrap folder, so their names must not be ones 13_bootstrap.py writes.
_paired_names = [PAIRED_CSV, PAIRED_RESULTS_TXT]
_boot_names = {"layer1_intervals.csv", "layer1_intervals.txt", "layer2_selection.csv", "layer2_selection.txt",
               "resamples_fold9.npz", "resamples_fold10.npz", "bootstrap_results.txt"}
if len(set(_paired_names)) != len(_paired_names) or set(_paired_names) & _boot_names:
    raise ValueError("config.py: the paired comparison file names must be distinct and must not be outputs of "
                     "13_bootstrap.py")

# ---------------------------------------------------------------- 28. NORM plus disease contradictions (26)
# How often NORM and at least one disease class are called positive on the same fold 10 ECG: by each
# Layer 2 model at its saved fold 9 thresholds, and in the cardiologist labels. Descriptive. The five
# classes are independent binary heads, each cut at its own threshold (section 26, comment above
# APP2_CONTRADICTION_NOTE), so nothing makes NORM exclusive of the others. README.md quotes these
# counts in its model cards; this file is where they come from.
CONTRA_MODELS = LAYER2_MODELS                  # XGBoost and CNN with their result folders (section 19)
CONTRA_FOLD = TEST_FOLD                        # fold 10, read from the saved predictions, never re-evaluated
CONTRA_NORMAL_CLASS = APP2_NORMAL_CLASS        # "NORM" (section 26)
CONTRA_DISEASE_CLASSES = [c for c in OUTCOMES if c != CONTRA_NORMAL_CLASS]   # MI, STTC, CD, HYP
CONTRA_LABEL_SOURCE = "cardiologists"          # the row for the reference labels
CONTRA_OUTPUT_DIR = LAYER2_OUTPUT_DIR          # results/layer2/
CONTRA_CSV = "norm_contradictions.csv"
CONTRA_TARGETS = [CONTRA_CSV, "norm_contradictions.txt"]
if CONTRA_NORMAL_CLASS not in OUTCOMES or len(CONTRA_DISEASE_CLASSES) != len(OUTCOMES) - 1:
    raise ValueError("config.py: CONTRA_NORMAL_CLASS must be one of OUTCOMES")
