# PTB-XL EXSU 500 Project - Group 10

## Project Overview
This project benchmarked three machine learning approaches for 12-lead ECG classification and evaluated whether classification performance is equitable across sex and age groups, with a focused analysis of left ventricular hypertrophy (LVH) detection.

## Project structure

```
ptbxl-multi-beat/
├── scripts/          pipeline scripts 01 to 26, run in order
│   └── config.py     every setting, path, fold, threshold rule and feature list
├── results/          aggregate CSVs, .txt notes and figures (per-ECG files are not published)
├── data/cleaned/     cohort notes (the cohort CSVs are not published)
├── app/              Streamlit case viewer, runs locally with the data
├── .streamlit/       app settings: no usage telemetry, local address only
├── results_visual.html visual results storybook
├── README.md
├── LICENSE           MIT
└── requirements.txt
```


## Datasets
- PTB-XL V1.0.3 accessible here: https://physionet.org/content/ptb-xl/1.0.3/
- PTB-XL+ V1.0.1 accessible here: https://physionet.org/content/ptb-xl-plus/1.0.1/

**License:** Open access, Creative Commons Attribution 4.0 (CC-BY 4.0)

PTB-XL contains 21799 clinical 12-lead ECG 10 seconds recordings, annotated by up to two cardiologists with 71 SCP-ECG diagnostic statements, organised into 5 diagnostic superclasses and 24 subclasses. Sex is recorded as a binary biological variable.
PTB-XL+ adds pre-extracted ECG features (amplitudes, intervals, axes) from three algorithms: GE Marquette 12SL (v243) and the University of Glasgow program (both commercial), and ECGDeli (open source), plus 12SL automatic diagnostic statements. This project uses the 12SL features.


## Research Question 
- Primary: Do ML models for ECG superclass classification agree equally well with cardiologist labels for men and women, and does any sex gap vary with model complexity?
- Secondary (exploratory): How does agreement vary across age groups (18 to 39, 40 to 60, 61 to 75, over 75)?

## Roadmap
**Sanity check: reproduced the published plain 1D CNN result on PTB-XL (Strodthoff et al. 2021).**  
Passed. Fold 10 macro AUROC 0.9258 against published 0.925.

**Layer 1: Five-superclass classification (primary analysis)**  
Classified the PTB-XL diagnostic superclasses NORM, MI, STTC, CD and HYP with three models (baseline, XGBoost, CNN) reported in the manuscript; LASSO was also trained but excluded from the equity analysis after the pre-specified fold 9 selection rule (results in the repository).
Pacemaker ECGs and patients under 18 were excluded.

**Models:** baseline (logistic regression on 4 ECG printout measurements), LASSO logistic regression, XGBoost, and a plain 1D CNN.

**Evaluation:** macro AUROC on the held-out test fold (fold 10, human-validated records only), AUPRC, sensitivity and specificity at a threshold set on fold 9 (Youden's J), SHAP feature importance for XGBoost and attribution maps for the CNN.

**Layer 2: Demographic equity analysis**  
Stratified XGBoost and CNN by sex and four age bands (18-39, 40-60, 61-75, over 75). Macro AUROC sex gap: -0.017 (-0.031 to -0.004) for both models.

**Layer 3: Interface**  
Built an interactive Streamlit case viewer with a quiz-style five-step reveal across eight test-fold cases (see Case viewer app).

**Layer 4: LVH agreement analysis**  
Compared four guideline criteria, the 12SL algorithm, and two LVH-specific models on LVH detection agreement with cardiologists, stratified by sex.

## Case viewer app

An interactive Streamlit app that walks through eight real test-fold ECGs in a quiz-style format: guess the cardiologist's diagnosis, then compare with the models step by step.

![Home page](results/figures/app_home.png)

The app runs locally only. It needs a local copy of PTB-XL and PTB-XL+ under `data/raw/` and the pipeline outputs under `results/`.

```powershell
cd path\to\ptbxl-multi-beat
.\.venv\Scripts\python.exe app/build_cases.py
.\.venv\Scripts\python.exe -m streamlit run app/app.py
```

Then open in the terminal.

## CRediT
P. Ukpabio led the conceptualization, wrote the software, performed the formal analysis, and contributed to writing the original draft and review and editing. M. Patel supported the conceptualization, conducted investigation, and contributed to writing the original draft and review and editing. S. Wang supported the conceptualization, conducted investigation, and contributed to writing the original draft and review and editing. I. Yogeswaran supported the conceptualization, led data curation, and contributed to writing the original draft, editing, and review and editing.

## Results

Fold 10 (held-out test fold), 95% patient-level bootstrap intervals.

| Model | Macro AUROC (95% CI) | Macro AUPRC |
|---|---|---|
| Baseline (4 routine measurements) | 0.698 (0.682 to 0.714) | 0.457 |
| XGBoost (772 12SL features) | 0.934 (0.927 to 0.941) | 0.841 |
| CNN (raw 12-lead waveform) | 0.930 (0.923 to 0.936) | 0.825 |

Sex gap in macro AUROC (women minus men): -0.017 (-0.031 to -0.004) for both XGBoost and CNN. The CNN missed 17.9% of MI in women compared to 7.4% in men.

LVH agreement: Cornell voltage missed 43.1 percentage points fewer LVH in women than in men (-0.431, -0.568 to -0.285) but made 11.3 points more false calls in women. Both learned models missed fewer women with no extra false calls.

Full results are in the `results/` folder.

## How to reproduce

All scripts read settings from `scripts/config.py`. Fold 10 is evaluated once per model.

Run the scripts in `scripts/` in this order with `.venv\Scripts\python.exe` from the repository root.

**Data preparation**
- `01_prepare_data.py`: builds the five outcome labels, applies the exclusion rules and joins the 12SL features.

**Sanity check**
- `02_run1_cnn.py`: trains fcn_wang on folds 1 to 8 and checks fold 10 macro AUROC against the published 0.925.

**Layer 1 models**
- `03_run2_baseline.py`: unpenalised logistic regression on 4 printout measurements, one per superclass.
- `04_run2_lasso.py`: L1-penalised logistic regression on the 12SL features, one per superclass.
- `05_run2_xgboost.py`: gradient-boosted trees on the 12SL features, one per superclass.
- `08_run2_cnn.py`: fcn_wang trained on the raw 100 Hz 12-lead waveform.

**Interpretability**
- `06_run2_xgboost_shap.py`: exact TreeSHAP for the final XGBoost models.
- `07_combined_curves.py`: one ROC and one PR figure per model.
- `09_run2_cnn_attribution.py`: guided Grad-CAM and integrated gradients for the CNN on fold 10, with weight-randomisation checks.
- `10_attribution_amplitude_check.py`: compares per-lead attribution shares with per-lead signal amplitude.
- `11_signed_ig_randomisation.py`: repeats the randomisation check for signed integrated gradients.
- `12_randomised_excess.py`: signed integrated gradients for fold 10 true positives against a randomised model.

**Bootstrap and Layer 2**
- `13_bootstrap.py`: patient-level bootstrap resamples, Layer 1 intervals and the fold 9 model selection.
- `14_layer2.py`: AUROC and AUPRC by sex and age band, and the sex gap per model.
- `22_threshold_metrics.py`: sensitivity and specificity at the fold 9 thresholds, overall, by sex and by age band.
- `26_norm_contradictions.py`: counts fold 10 ECGs called NORM and a disease class at once, per model and in the cardiologist labels.

**LVH analysis**
- `15_lvh_cohort.py`: builds the LVH cohort table every later LVH script reads.
- `16_lvh_xgboost.py`: tunes and fits a binary XGBoost model for cardiologist LVH.
- `17_lvh_cnn.py`: trains fcn_wang on the raw waveform for cardiologist LVH.
- `18_lvh_agreement.py`: agreement of the seven LVH sources with cardiologists, by sex and age band.
- `19_lvh_gee_sensitivity.py`: GEE discordance models and the sensitivity analyses.
- `20_lvh_run_all.py`: runs the LVH steps in order.
- `21_lvh_report.py`: collects every LVH table into one report.
- `23_fig_lvh_sex.py`: the LVH by sex figure.

**Post hoc**
- `24_layer2_baseline_sex_gap_posthoc.py`: sex gap for the baseline model.
- `25_xgb_vs_cnn_fold10_posthoc.py`: XGBoost minus CNN AUROC on fold 10.

## Model card: XGBoost

- **Intended use:** Research demonstration of ECG superclass classification. Not for clinical use.
- **Training data:** PTB-XL folds 1-8 (16,958 ECGs), 12SL features from PTB-XL+ (772 features).
- **Evaluation data:** PTB-XL fold 10 (2,143 ECGs), human-validated.
- **Metrics:** Macro AUROC 0.934 (0.927 to 0.941), macro AUPRC 0.841 (0.825 to 0.856).
- **Known limitations:** Sex gap in MI sensitivity (-0.056, -0.108 to -0.006); NORM and a disease class called simultaneously on 10.6% of fold 10; no external validation; cardiologist labels as reference, not imaging; trained on one German hospital's data.
- **Not validated on:** patients under 18 (excluded), paced rhythms (excluded), non-European populations.

## Model card: CNN (fcn_wang)

- **Intended use:** Research demonstration of ECG superclass classification. Not for clinical use.
- **Training data:** PTB-XL folds 1-8 (16,958 ECGs), raw 12-lead waveform at 100 Hz.
- **Evaluation data:** PTB-XL fold 10 (2,143 ECGs), human-validated.
- **Metrics:** Macro AUROC 0.930 (0.923 to 0.936), macro AUPRC 0.825 (0.809 to 0.841).
- **Known limitations:** Sex gap in MI sensitivity (-0.104, -0.162 to -0.050); NORM and a disease class called simultaneously on 16.9% of fold 10; no external validation; cardiologist labels as reference, not imaging; trained on one German hospital's data.
- **Not validated on:** patients under 18 (excluded), paced rhythms (excluded), non-European populations.

## License

Code: MIT License (see [LICENSE](LICENSE)). Data: Creative Commons Attribution 4.0 (CC BY 4.0).

## Use of Generative AI statement

We used generative AI throughout this project and describe each use here.

Code: P. Ukpabio wrote the analysis code with Claude Code (Anthropic) as a coding assistant, using Claude Opus 4.6 and later Claude Opus 5.5. P. Ukpabio specified every analytical step (cohort exclusions, data splits, models, thresholds, metrics and equity analyses) and wrote or edited parts of the code directly. Claude Code drafted other parts from those instructions and helped with debugging. P. Ukpabio reviewed each script and its outputs and approved all code before it was committed. 

Pipeline audit: Claude Fable 5.2 audited the full repository. It reproduced the reported numbers from the saved outputs, checked for leakage between the training, validation and test folds, and checked that patient-level data stayed on the local machine. P. Ukpabio reviewed every flagged issue and decided each fix.

Manuscript: ChatGPT (OpenAI, GPT-6) and Claude Opus 4.6 and 5.5 were used for language editing and formatting. No AI text was inserted without author revision.

Learning: P. Ukpabio used Claude as a learning partner throughout the project, to build an understanding of the machine learning and statistical concepts.

All interpretation was reviewed and approved by the authors, and all cited references were checked against the original publications. We take full responsibility for this work.

## Pauleen's Gift

I've struggled with numbers for the longest time. Coding, statistics, machine learning and everything in between never came easy, especially as textbooks and papers are dense, tables are exhausting, and sometimes the simplest question, "what did you actually find?", gets buried under jargon that my brain has a hard time processing.

So I made this with Claude. A visual walkthrough of our entire project, designed for anyone who finds walls of text and code overwhelming. No jargon without a plain-language definition. No table without a picture that tells the same story. If I could understand it, you can too.

Open [results_visual.html](results_visual.html) in your browser, or [view it live here](https://drhidden.github.io/ptbxl-multi-beat/results_visual.html).

I still struggle, but asking the dumbest questions, going back to foundations, making things as simple as they possibly can be, that is what has carried me this far. And honestly, so has artificial intelligence. I know people have strong opinions about AI in academia. But being able to go back and forth with a model, challenge it, get challenged back, break a concept down a million different ways until it clicks, while understanding that the model has limitations and that every decision is still mine to make, has been one of the most useful learning tools I have ever had. This page is proof of that, not proof that AI did my work, but proof that I was able to maximally use AI to build a pipeline and to understand my work well enough to explain it to a child.
