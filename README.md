# Bayesian Credit Risk & Uncertainty-Aware Decision System

A Bayesian credit-risk modeling project that goes beyond a simple binary default prediction. The system estimates probability of default, quantifies posterior uncertainty, evaluates predictive performance against conventional machine-learning baselines, and converts probabilistic predictions into an uncertainty-aware credit-risk decision layer.

## 1. Project Overview

Traditional credit-risk models often produce a single probability or a hard decision such as:

> This applicant has a 32% probability of default.

That number can hide an important question:

> **How certain are we about that probability?**

This project addresses that problem using **Bayesian Logistic Regression**.

Instead of estimating each model coefficient as one fixed number, the Bayesian model estimates a posterior distribution for the coefficients. These posterior distributions are propagated into customer-level predictions.

For each test observation, the system produces:

- Posterior mean default probability
- 95% credible interval
- Probability that risk exceeds a chosen threshold
- Final risk decision
- Risk-band and cost-sensitivity analysis

Overall flow:

**Data → EDA → Bayesian Modeling → Model Comparison → Uncertainty → Risk Decision**

---

## 2. Business Problem

Credit institutions need to identify customers who are more likely to default while balancing two competing risks.

### False negatives

A genuinely risky customer is classified as safe.

Potential consequence:

- Credit loss
- Higher expected loss
- Poor portfolio quality

### False positives

A relatively safe customer is classified as risky.

Potential consequence:

- Lost business
- Rejected customers
- Reduced lending opportunities

A useful credit-risk system should therefore ask:

> How probable is default, how uncertain is that estimate, and what decision should be made given the business threshold and cost of mistakes?

This project focuses on that decision-support layer.

---

## 3. Objectives

1. Clean and validate the credit dataset.
2. Explore statistical relationships between applicant characteristics and default.
3. Build a Bayesian Logistic Regression model.
4. Compare Bayesian predictions with conventional ML models.
5. Build an uncertainty-aware risk decision layer.

---

## 4. Dataset

The project uses the **German Credit dataset**.

Raw data:

```text
data/GermanCredit.csv
```

Cleaned data:

```text
data/german_credit_cleaned.csv
```

The modeling workflow uses the cleaned and validated data before training the Bayesian model.

---

## 5. Project Architecture

```text
                         ┌─────────────────────┐
                         │   German Credit     │
                         │       Dataset       │
                         └──────────┬──────────┘
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │ 01 Data Cleaning    │
                         │ Validation & Prep    │
                         └──────────┬──────────┘
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │ 02 EDA & Statistical│
                         │ Evidence            │
                         └──────────┬──────────┘
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │ 03 Bayesian Model   │
                         │ Logistic Regression │
                         └──────────┬──────────┘
                                    │
                         ┌──────────┴──────────┐
                         ▼                     ▼
              ┌──────────────────┐   ┌──────────────────┐
              │ Posterior        │   │ Predictive      │
              │ Distributions    │   │ Probabilities   │
              └────────┬─────────┘   └────────┬─────────┘
                       │                      │
                       └──────────┬───────────┘
                                  ▼
                       ┌─────────────────────┐
                       │ 04 Model Comparison │
                       │ & Feature Importance│
                       └──────────┬──────────┘
                                  │
                                  ▼
                       ┌─────────────────────┐
                       │ 05 Risk Decision    │
                       │ Analysis             │
                       └──────────┬──────────┘
                                  │
                                  ▼
                       ┌─────────────────────┐
                       │ Uncertainty-Aware   │
                       │ Credit Decision     │
                       └─────────────────────┘
```

---

## 6. Notebook Pipeline

### 01 — Data Cleaning

`notebook/01_data_cleaning.ipynb`

Responsibilities:

- Load raw German Credit data
- Inspect data structure
- Validate target variable
- Handle data-quality issues
- Prepare modeling-ready data
- Save cleaned data

Output:

```text
data/german_credit_cleaned.csv
```

### 02 — EDA & Statistical Evidence

`notebook/02_data_eda.ipynb`

The notebook investigates:

- Target distribution
- Numerical-variable distributions
- Categorical-variable distributions
- Default-rate comparisons
- Relationships between predictors and default
- Statistical evidence supporting the modeling stage

The purpose is to understand which characteristics appear to be associated with credit risk before fitting the Bayesian model.

### 03 — Bayesian Logistic Regression

`notebook/03_bayesian_model.ipynb`

This is the core modeling notebook.

### 04 — Model Comparison

`notebook/04_model_comparison.ipynb`

The Bayesian model is compared with conventional machine-learning baselines.

### 05 — Risk Decision Analysis

`notebook/05_risk_decision_analysis.ipynb`

The model outputs are converted into business-oriented risk analysis.

---

## 7. Bayesian Logistic Regression

The central model uses the logistic link:

```text
logit(p_i) = alpha + X_i beta
```

where:

- `p_i` = probability of default
- `alpha` = intercept
- `X_i` = predictor vector
- `beta` = regression coefficients

The Bayesian formulation places prior distributions on model parameters.

Example priors used in the project:

```text
alpha ~ Normal(0, 1.5)

beta_j ~ Normal(0, 1)
```

Continuous predictors are standardized so that coefficient priors operate on comparable scales.

Categorical predictors are one-hot encoded.

---

## 8. Why Bayesian Logistic Regression?

A conventional Logistic Regression model produces point estimates:

```text
beta_1 = 0.42
beta_2 = -0.18
beta_3 = 0.71
```

A Bayesian model instead produces posterior distributions:

```text
beta_1 -> posterior distribution
beta_2 -> posterior distribution
beta_3 -> posterior distribution
```

This allows the project to evaluate:

- Expected effect
- Parameter uncertainty
- Plausible ranges
- Uncertainty in predicted default probability

This is valuable in risk analysis because uncertainty itself can influence decisions.

---

## 9. Sampling

The Bayesian model uses **PyMC** and the **NUTS (No-U-Turn Sampler)** algorithm.

The sampling configuration includes:

```text
draws = 1000
tune = 1000
chains = 4
target_accept = 0.90
random_seed = 42
```

Posterior diagnostics include:

- `r_hat`
- Effective Sample Size
- Posterior means
- Credible intervals
- Trace plots
- Divergences

---

## 10. Train/Test Separation

The project uses a stratified train/test split.

The split is performed before learned preprocessing transformations.

Transformations such as:

- StandardScaler
- OneHotEncoder

are fitted using the training data only.

This prevents test-set information from leaking into the modeling pipeline.

---

## 11. Posterior Predictive Risk

After obtaining posterior parameter draws, the model generates predictions for the test set.

For each posterior draw:

```text
logit(p) = intercept + X beta
```

followed by the logistic transformation:

```text
p = sigmoid(logit(p))
```

This creates a distribution of predicted probabilities rather than only one probability.

For each observation the project calculates:

### Posterior mean

Average predicted probability across posterior draws.

### 95% Credible Interval

The interval between the 2.5th and 97.5th posterior percentiles.

### Threshold-risk probability

For the primary threshold:

```text
RISK_THRESHOLD = 0.30
```

the system calculates:

```text
P(predicted risk > 0.30)
```

This captures uncertainty about whether the customer's risk exceeds the decision threshold.

---

## 12. Risk Decision Layer

The final notebook converts model outputs into business-oriented analysis.

The decision layer considers:

- Posterior default probability
- Credible intervals
- Threshold-risk probability
- Risk bands
- Illustrative cost assumptions
- Threshold sensitivity
- Customer-level case studies

The overall logic is:

```text
Prediction
    ↓
Uncertainty
    ↓
Risk assessment
    ↓
Business decision
```

---

## 13. Risk Threshold

The primary decision threshold is:

```text
RISK_THRESHOLD = 0.30
```

This should be interpreted as an **illustrative business threshold**, not a universally optimal lending-policy cutoff.

Changing the threshold changes:

- Number of observations classified as risky
- False-positive/false-negative trade-offs
- Potential business costs
- Portfolio selection

The project therefore includes threshold sensitivity analysis.

---

## 14. Predictive Evaluation

The Bayesian model is evaluated using multiple metrics.

### ROC-AUC

Measures ranking ability.

Higher is better.

### Brier Score

Measures probabilistic prediction accuracy.

Lower is better.

### Log Loss

Measures the quality of predicted probabilities and penalizes confident incorrect predictions.

Lower is better.

### Accuracy

Measures classification performance after applying the selected threshold.

Accuracy is therefore treated as a threshold-dependent metric rather than the only measure of model quality.

---

## 15. Bayesian Model Results

The evaluated Bayesian model produced:

| Metric | Value |
|---|---:|
| ROC-AUC | 0.8115 |
| Brier Score | 0.1513 |
| Log Loss | 0.4735 |
| Accuracy @ 0.30 | 0.7500 |

These metrics should be interpreted together rather than relying only on accuracy.

---

## 16. Confusion Matrix

At the 0.30 threshold:

```text
[[102, 38],
 [ 12, 48]]
```

Interpretation:

```text
                 Predicted
                 0       1

Actual 0        102      38
Actual 1         12      48
```

Therefore:

- True Negatives = 102
- False Positives = 38
- False Negatives = 12
- True Positives = 48

This illustrates the trade-off produced by the selected risk threshold.

---

## 17. Model Comparison

The Bayesian model is compared against conventional baselines in:

```text
notebook/04_model_comparison.ipynb
```

The comparison framework includes:

- Frequentist Logistic Regression
- Tree-based models
- Boosting models
- Probability calibration
- ROC-AUC
- Brier score
- Log loss
- Feature importance

The purpose is not to assume Bayesian modeling is automatically better.

Instead, the project asks:

> **Does explicitly modeling uncertainty provide additional value compared with conventional predictive models?**

---

## 18. Feature Importance

The project stores both transformed-space and source-level feature importance:

```text
output/bayesian_feature_importance_transformed.csv
output/bayesian_feature_importance_source.csv
```

The transformed representation reflects the actual model matrix after encoding.

The source-level representation makes results easier to communicate using original business variables.

---

## 19. Output Artifacts

### Bayesian predictions

```text
output/bayesian_test_predictions.csv
```

Contains observation-level posterior prediction information.

### Bayesian metrics

```text
output/bayesian_metrics.csv
```

Stores model evaluation metrics.

### Calibration

```text
output/bayesian_calibration.csv
```

Supports calibration analysis.

### Posterior

```text
output/bayesian_posterior.nc
```

Stores the Bayesian posterior in NetCDF format.

### Risk decisions

```text
output/bayesian_risk_decisions.csv
```

Stores decision-oriented risk outputs.

### Risk bands

```text
output/risk_band_summary.csv
```

Summarizes observations across risk categories.

### Case studies

```text
output/risk_case_studies.csv
```

Provides illustrative customer-level risk examples.

### Cost sensitivity

```text
output/risk_cost_sensitivity.csv
```

Explores decisions under different illustrative cost assumptions.

### Threshold sensitivity

```text
output/risk_threshold_sensitivity.csv
```

Shows how classification changes as the decision threshold changes.

### Final decision summary

```text
output/final_decision_summary.csv
```

Provides consolidated decision-analysis results.

### Model metadata

```text
output/model_metadata.json
```

Stores reproducibility and model-configuration information.

---

## 20. Validation

The final risk-analysis notebook performs explicit validation checks for:

- Probability ranges
- Credible interval ordering
- Invalid risk probabilities
- Required prediction columns

The completed validation showed:

```text
Invalid p_risk values: 0
Invalid credible intervals: 0
```

This confirms that the generated risk probabilities were within `[0, 1]` and the credible intervals were correctly ordered.

---

## 21. Reproducibility

A fixed random seed is used:

```python
RANDOM_STATE = 42
```

The project separates:

- Raw data
- Cleaned data
- Analysis notebooks
- Model outputs
- Decision outputs

This makes the workflow easier to reproduce and audit.

---

## 22. Project Structure

```text
BAYESIAN_CREDIT_RISK_PROJECT/
│
├── data/
│   ├── GermanCredit.csv
│   └── german_credit_cleaned.csv
│
├── notebook/
│   ├── 01_data_cleaning.ipynb
│   ├── 02_data_eda.ipynb
│   ├── 03_bayesian_model.ipynb
│   ├── 04_model_comparison.ipynb
│   └── 05_risk_decision_analysis.ipynb
│
├── output/
│   ├── bayesian_calibration.csv
│   ├── bayesian_feature_importance_source.csv
│   ├── bayesian_feature_importance_transformed.csv
│   ├── bayesian_metrics.csv
│   ├── bayesian_posterior.nc
│   ├── bayesian_risk_decisions.csv
│   ├── bayesian_test_predictions.csv
│   ├── causal_summary.csv
│   ├── final_decision_summary.csv
│   ├── model_metadata.json
│   ├── risk_band_summary.csv
│   ├── risk_case_studies.csv
│   ├── risk_cost_sensitivity.csv
│   └── risk_threshold_sensitivity.csv
│
├── src/
├── tests/
├── requirements.txt
├── README.md
└── .gitignore
```

`src/` is intentionally available for future reusable production/scoring components. The current implementation is primarily notebook-driven.

---

## 23. Technology Stack

- **Python**
- **pandas** — data manipulation
- **NumPy** — numerical computation
- **Matplotlib** — visualization
- **scikit-learn** — preprocessing, baseline models, and evaluation
- **PyMC** — Bayesian inference
- **ArviZ** — posterior diagnostics and Bayesian analysis
- **SciPy** — statistical functionality
- **CSV / JSON / NetCDF** — artifact storage

---

## 24. How to Run

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd BAYESIAN_CREDIT_RISK_PROJECT
```

### 2. Create a virtual environment

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run notebooks in order

```text
01_data_cleaning.ipynb
        ↓
02_data_eda.ipynb
        ↓
03_bayesian_model.ipynb
        ↓
04_model_comparison.ipynb
        ↓
05_risk_decision_analysis.ipynb
```

The order matters because later notebooks depend on artifacts generated by earlier stages.

---

## 25. Important Modeling Considerations

### No causal claim

Association between a predictor and default risk does not establish causality.

### Threshold is illustrative

The 0.30 threshold is a decision-analysis choice and not a universal lending-policy cutoff.

### Bayesian is not automatically superior

The project explicitly compares Bayesian modeling with conventional predictive models.

### Cost assumptions are illustrative

The cost-sensitivity analysis demonstrates how business assumptions can affect decisions. Real deployment would require domain-specific loss estimates.

### Model limitations

The model is based on the available dataset and should not be treated as a complete representation of real-world credit behavior.

---

## 26. Key Takeaway

The central contribution is not simply:

> **Build a model that predicts default.**

Instead, the project demonstrates:

```text
Clean Data
    ↓
Explore Statistical Evidence
    ↓
Bayesian Logistic Regression
    ↓
Posterior Distributions
    ↓
Probabilistic Predictions
    ↓
Prediction Uncertainty
    ↓
Predictive Evaluation
    ↓
Model Comparison
    ↓
Risk Thresholds
    ↓
Cost & Threshold Sensitivity
    ↓
Credit-Risk Decision Support
```

The result is an **uncertainty-aware credit-risk decision-support system** rather than a standalone classification model.

---

## 27. Future Improvements

Potential extensions include:

- Hierarchical Bayesian models for customer segments
- Time-dependent credit-risk modeling
- Survival analysis for time-to-default
- Bayesian model averaging
- More advanced probability calibration
- Expected-loss modeling using exposure and loss-given-default
- Cost-sensitive threshold optimization
- Portfolio-level risk aggregation
- Model monitoring and drift detection
- API-based production scoring
- Automated model retraining
- Explainability dashboards
- Fairness and bias analysis

---

## 28. Disclaimer

This repository is an educational and portfolio project.

The model, thresholds, costs, and decision rules are illustrative and should not be used directly for real-world lending decisions without appropriate validation, regulatory review, domain expertise, monitoring, and governance.

---

## Author

**Md Raja Istekhar**

Quantitative Economics & Data Science  
Birla Institute of Technology, Mesra
