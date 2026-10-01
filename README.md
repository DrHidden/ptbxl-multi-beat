# PTB-XL EXSU 500 Project

## Project Overview
This project benchmarks machine learning approaches for 12-lead ECG classification using the datasets above. We will compare three model families across five diagnostic superclasses and evaluate whether classification performance is equitable across sex and age groups.


## Datasets
- PTB-XL V1.0.3 accessible here: https://physionet.org/content/ptb-xl/1.0.3/
- PTB-XL+ V1.0.1 accessible here: https://physionet.org/content/ptb-xl-plus/1.0.1/

**License:** Open access, Creative Commons Attribution 4.0 (CC-BY 4.0)

PTB-XL contains 21799 clinical 12-lead ECG 10 seconds recordings, annotated by up to two cardiologists with 71 SCP-ECG diagnostic statements, organised into 5 diagnostic superclasses and 24 subclasses. 
PTB-XL+ adds pre-extracted ECG features (voltages, intervals, axes) computed by two  independent commercial algorithms (GE 12SL, University of Glasgow).


## Research Question 
Do ML models for ECG superclass classification perform equitably across sex and age groups, and do performance gaps vary by model complexity?

## Roadmap
**Layer 1: Five-superclass classification (primary analysis)**  
Train and compare three models on PTB-XL diagnostic superclasses: NORM, MI, STTC, CD, HYP.

**Models:**  logistic regression (statistical baseline), XGBoost (classical ML), and a deep learning model yet to be decided (1D CNN vs ResNet)

**Evaluation:**   macro AUROC on held-out test fold (fold 10, human-validated records only), AUPRC, sensitivity and specificity at stated threshold, calibration curve, SHAP feature importance and/or saliency map

**Layer 2: Demographic equity analysis**  
Stratify Layer 1 performance by sex and age group (<40, 40-60,>60). Report macro AUROC per subgroup per model. Assess whether performance gaps are consistent across model families.

**Layer 3: Interface**  
Streamlit app 

## Future analysis 

*Planned for post-course publication:*

- LVH binary classification using PTB-XL+ pre-extracted voltage features plus demographic and anthropometric data. 
- SHAP feature attribution on XGBoost. 
- Three-way concordance analysis comparing model predictions, cardiologist labels, and 12SL automatic diagnostic statements. 
- Demographic stratification of concordance patterns by sex and age group.

## Team  
- Idila Yogeswaran (writing lead)
- Maya Patel (writing lead)
- Pauleen Ukpabio (modelling and interface lead)
- Sabrina Wang (data lead)
