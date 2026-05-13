# SHAP-and-Feature-necessity

## Overview

SHAP (SHapley Additive exPlanations) is widely used to interpret machine learning models and is increasingly adopted for feature selection workflows:

```python
low SHAP importance → remove feature
```

However, SHAP explains how features contribute to predictions within a trained model — not necessarily whether the model truly depends on those features.

This project investigates the discrepancy between:

- SHAP attribution
- Actual predictive necessity measured through feature ablation

using an Employee Attrition prediction task with XGBoost and TreeSHAP.

The main research question is:

> Does SHAP truly reflect feature necessity?

---

## Important Note

The original implementation of this project was partially lost due to source code issues.

This repository is a reconstructed version of the experimental pipeline based on the methodology described in the accompanying paper.

As a result:

- Some preprocessing steps may differ from the original implementation
- Experimental metrics may not exactly match the paper
- The reconstructed pipeline currently produces slightly higher scores in several experiments

Despite these differences, the core methodology and research direction remain consistent.

---

## Research Motivation

Many existing projects and papers use SHAP values directly for feature selection:

```python
if SHAP(feature) is low:
    remove(feature)
```

This implicitly assumes:

> low SHAP importance = low necessity

However, this assumption may fail in the presence of:

- correlated features
- redundant information
- nonlinear interactions
- multicollinearity

A feature may receive a high SHAP attribution while not being truly necessary for model performance.

This project attempts to validate SHAP empirically through retraining-based feature group ablation.

---

## Dataset

Dataset: IBM HR Analytics Employee Attrition Dataset

Task:
- Binary classification
- Predict employee attrition

Characteristics:
- 1470 employee records
- Strong class imbalance
- Mixed numerical and categorical features

---

## Models and Tools

### Machine Learning
- XGBoost
- Logistic Regression

### Explainability
- SHAP (TreeSHAP)

### Analysis
- Correlation Matrix
- Feature Grouping
- Feature Ablation
- F1-score comparison

---

## Methodology

### 1. Baseline Model Training

A baseline XGBoost model is trained using the full feature set after preprocessing and class balancing.

Evaluation metrics:
- Accuracy
- F1-score
- ROC-AUC

---

### 2. SHAP Attribution

TreeSHAP is applied to compute feature attributions.

Global importance is estimated using:

```python
mean(abs(SHAP))
```

for each feature.

---

### 3. Correlated Feature Grouping

Instead of removing individual features independently, highly correlated features are grouped together.

This is important because correlated variables may contain redundant information.

Removing only one feature may underestimate its true contribution because other correlated features can compensate.

Feature groups are constructed using:
- correlation thresholding
- graph connected components

---

### 4. Feature Group Ablation

For each feature group:

1. Remove the entire group
2. Retrain XGBoost
3. Measure performance change
4. Compare performance drop with SHAP attribution

This allows us to evaluate whether SHAP reflects true predictive necessity.

---

## Exploratory Data Analysis (EDA)

Several preprocessing and exploratory analysis steps were performed:

- Missing value inspection
- Correlation analysis
- Class imbalance analysis
- Redundant feature removal
- One-hot encoding analysis

Key findings:
- Significant multicollinearity exists among salary/seniority-related features
- Some engineered or correlated features reduced generalization performance

---

## Key Findings

The experiments reveal several important observations:

- SHAP attribution does not always align with feature necessity
- Removing highly attributed features sometimes improved model generalization
- Correlated features can inflate SHAP importance
- Logistic Regression occasionally generalized better than XGBoost on this dataset

These findings suggest that:

> SHAP measures contribution within a trained model, not necessarily causal or predictive necessity.

---

## Limitations

This project has several limitations:

- Dependency detection relies mainly on linear correlation
- Nonlinear feature interactions are not fully captured
- Only a single dataset was evaluated
- Retraining instability may affect ablation results

---

## Future Work

Potential future directions include:

- Synthetic datasets with known ground-truth logic
- Causal dependency analysis
- Permutation importance comparison
- Graph-based feature dependency modeling
- Interaction-aware attribution methods

## Paper

The full paper discussing the methodology and findings is included in the `Final-paper/` directory.

---

## Author

Minh Hoang
