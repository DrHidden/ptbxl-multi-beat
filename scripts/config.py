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
