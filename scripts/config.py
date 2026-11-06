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
RUN2_EXCLUDE_PACEMAKER = True    # pacemaker ECGs: their rhythm and atrial measures are not comparable
MIN_AGE = 18                     # exclude age < 18: the model population is adults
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
