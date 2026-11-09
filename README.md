# PTB-XL EXSU 500 Project - Group 10

## Project Overview
This project benchmarks machine learning approaches for 12-lead ECG classification using the datasets below. We will compare four models across five diagnostic superclasses and evaluate whether classification performance is equitable across sex and age groups.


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
**Sanity Check:Reproduce the published plain 1D CNN result on PTB-XL (Strodthoff et al. 2021, super-diagnostic macro AUROC 0.925) with the same training settings** Accepted if fold 10 macro AUROC is within 0.01 of 0.925.

**Layer 1: Five-superclass classification (primary analysis)**  
Train and compare four models on PTB-XL diagnostic superclasses: NORM, MI, STTC, CD, HYP.
Pacemaker ECGs and patients under 18 are excluded.

**Models:** printout baseline (logistic regression on 4 ECG printout measurements), LASSO logistic regression, XGBoost, and a plain 1D CNN.

**Evaluation:**   macro AUROC on held-out test fold (fold 10, human-validated records only), AUPRC, sensitivity and specificity at a threshold set on fold 9 (Youden's J), SHAP feature importance and/or saliency map

**Layer 2: Demographic equity analysis**  
Stratify Layer 1 performance by sex and age group (18 to 39, 40 to 60, 61 to 75, over 75). Report macro AUROC per subgroup per model. Assess whether performance gaps are consistent across model families.

**Layer 3: Interface**  
Streamlit app 

## Future analysis 

*Planned for post-course publication:*

- Research question: Which components of 12SL's LVH rule, and which guideline criteria, account for sex and age differences in ECG-LVH agreement with cardiologists, and do learned models show the same pattern?
- Du et al. (2026) showed that disagreement between the GE 12SL algorithm and cardiologists on left ventricular hypertrophy (LVH) varies by sex and age, and hypothesized that fixed thresholds misalign with demographic differences in ECG physiology. Using the 12SL rule specification and the per-ECG record of which 12SL LVH component fired (available in PTB-XL+), we will decompose 12SL's LVH decision by component, compare it with guideline criteria (Sokolow-Lyon, R in aVL, Cornell voltage, Peguero-Lo Presti) and learned models, and examine agreement with cardiologist labels by sex and by the same age groups as the main study. 12SL statements labelled "may be normal variant" are not counted as LVH in the primary analysis and are added in a sensitivity analysis. 

## Team  
- Idila Yogeswaran (writing lead)
- Maya Patel (writing lead)
- Pauleen Ukpabio (modelling and interface lead)
- Sabrina Wang (data lead)
