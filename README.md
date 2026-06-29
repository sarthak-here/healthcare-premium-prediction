# Health Insurance Premium Predictor

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.22-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-F7931E?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-4CAF50)
![License](https://img.shields.io/badge/License-MIT-green)

A machine learning web application that predicts annual health insurance premiums for individuals based on demographic, lifestyle, and medical history features. Built on a real-world dataset of **50,000 records**, the model achieves **R² > 0.98** across both customer segments using a custom age-based segmentation strategy.

---

## Problem Statement

Insurance companies need to price premiums accurately — underpricing leads to losses, overpricing loses customers. The challenge is building a model that generalizes well across a diverse customer base, especially when risk profiles vary significantly between age groups.

---

## Dataset

| Property | Value |
|---|---|
| Records | 50,000 |
| Features | 13 |
| Target | `Annual_Premium_Amount` (INR) |
| Target Range | ₹3,501 – ₹43,471 |
| Target Mean | ~₹15,767 |

**Features used:**

| Feature | Type | Description |
|---|---|---|
| Age | Numeric | Customer age (18–100) |
| Gender | Categorical | Male / Female |
| Region | Categorical | Northwest / Northeast / Southeast / Southwest |
| Marital Status | Categorical | Married / Unmarried |
| Number of Dependants | Numeric | 0–5 |
| BMI Category | Categorical | Normal / Obesity / Overweight / Underweight |
| Smoking Status | Categorical | No Smoking / Occasional / Regular |
| Employment Status | Categorical | Salaried / Self-Employed / Freelancer |
| Income Level | Ordinal | <10L / 10L–25L / 25L–40L / >40L |
| Income (Lakhs) | Numeric | Annual income in lakhs INR |
| Medical History | Categorical | 9 possible disease combinations |
| Insurance Plan | Ordinal | Bronze / Silver / Gold |
| Genetical Risk | Numeric | 0–5 (inherited risk score) |

---

## Key Insight — Why Segmentation?

The initial unified XGBoost model achieved **R² = 0.978** overall, but **29.97% of predictions had >10% error**. Drilling into the errors revealed they were concentrated almost entirely in **customers aged ≤ 25**.

Young customers have a fundamentally different premium structure — their premiums are driven far more by genetical risk and insurance plan tier than by accumulated medical history. A single model can't serve both populations well.

**Solution: Train two separate, specialized models.**

```
Age ≤ 25  →  Linear Regression   (simpler risk profile, near-perfect linear relationship)
Age > 25  →  XGBoost (tuned)     (complex interactions, non-linear risk accumulation)
```

---

## ML Pipeline

### 1. Data Cleaning
- Converted negative dependent counts to absolute values
- Removed age outliers (> 100)
- Capped income at the 99.9th percentile (₹100L) to remove extreme outliers
- Normalized 6 variants of smoking status into 3 clean categories
- Dropped ~92 rows with missing values in key categorical columns

### 2. Feature Engineering
- **Medical Risk Score**: Parsed `medical_history` strings into individual diseases, assigned risk weights (heart disease=8, diabetes=6, high blood pressure=6, thyroid=5), summed and min-max normalized to `normalized_risk_score`
- **Insurance Plan**: Ordinal encoded (Bronze=1, Silver=2, Gold=3)
- **Income Level**: Ordinal encoded (<10L=1, 10L–25L=2, 25L–40L=3, >40L=4)
- One-hot encoding (drop_first) for all nominal categoricals

### 3. VIF Analysis
- `income_level` showed VIF ~12–14 (highly collinear with `income_lakhs`) and was dropped from the feature set

### 4. Scaling
- MinMaxScaler applied to numeric features: `age`, `number_of_dependants`, `income_lakhs`, `insurance_plan`, `genetical_risk`
- Separate scalers fitted on each segment to avoid data leakage

### 5. Model Selection

**Young segment (age ≤ 25):**

| Model | Train R² | Test R² | Extreme Errors (>10%) |
|---|---|---|---|
| Linear Regression | 0.9883 | **0.9887** | **2.14%** |
| Ridge Regression | 0.9881 | 0.9885 | 2.18% |
| XGBoost | 0.9901 | 0.9889 | 2.09% |

→ **Linear Regression chosen** — near-identical performance, interpretable, no risk of overfitting.

**Rest segment (age > 25):**

| Model | Train R² | Test R² | Extreme Errors (>10%) |
|---|---|---|---|
| Linear Regression | 0.9534 | 0.9538 | 8.7% |
| Ridge Regression | 0.9533 | 0.9537 | 8.8% |
| XGBoost (tuned) | 0.9975 | **0.9948** | **0.32%** |

→ **XGBoost chosen** — substantial improvement due to non-linear interactions in older customer risk profiles.

**XGBoost hyperparameter tuning (RandomizedSearchCV, 3-fold CV):**
- `n_estimators`: 50
- `max_depth`: 5
- `learning_rate`: 0.1
- CV R²: 0.9971

---

## Results Summary

| Segment | Model | Test R² | Extreme Errors (>10%) |
|---|---|---|---|
| Baseline (full dataset) | XGBoost | 0.9782 | 29.97% |
| Young (age ≤ 25) | Linear Regression | **0.9887** | **2.14%** |
| Rest (age > 25) | XGBoost | **0.9948** | **0.32%** |

Segmentation reduced extreme prediction errors by **~93%** for young customers and **~99%** for the rest.

---

## Streamlit App

The web app takes 12 user inputs via a clean 4×3 grid layout and routes predictions through the correct model based on age.

```bash
streamlit run main.py
```

**Input fields:**

- Age, Number of Dependants, Income (Lakhs)
- Genetical Risk (0–5), Insurance Plan, Employment Status
- Gender, Marital Status, BMI Category
- Smoking Status, Region, Medical History

---

## Project Structure

```
├── main.py                  # Streamlit web application
├── prediction_helper.py     # Inference pipeline (preprocessing + routing)
├── requirements.txt
├── artifacts/
│   ├── model_young.joblib   # Linear Regression (age ≤ 25)
│   ├── model_rest.joblib    # XGBoost (age > 25)
│   ├── scaler_young.joblib  # MinMaxScaler for young segment
│   └── scaler_rest.joblib   # MinMaxScaler for rest segment
```

---

## Setup

```bash
git clone https://github.com/sarthak-here/healthcare-premium-prediction.git
cd healthcare-premium-prediction
pip install -r requirements.txt
streamlit run main.py
```

---

## Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3.10 |
| ML | scikit-learn, XGBoost |
| Data | Pandas, NumPy |
| Statistics | statsmodels (VIF analysis) |
| Visualization | Matplotlib, Seaborn |
| App | Streamlit |
| Serialization | Joblib |
