# Heart Disease Prediction: Comparative Analysis of Machine Learning Models

## Project files

| File | What it is |
|---|---|
| `ML_Project.ipynb` | Jupyter notebook with 5 code cells: data loading, EDA, model training and testing, model comparison, final input prediction |
| `index.html` | Frontend page (form, validation, prediction). Open it by double-clicking; no server or install needed |
| `styles.css` | Stylesheet for the frontend page (light and dark theme, mobile layout) |
| `README.md` | This document |
| `../heart_disease_prediction_2026.csv` | Dataset (in the parent folder) |

## 1. Problem statement and objectives

**Problem:** Predict whether a patient has heart disease from demographic, lifestyle, medical-history and clinical-measurement data.

**Objectives**
- Understand and check the dataset (shape, types, missing values, duplicates, outliers, balance).
- Preprocess without data leakage.
- Build a baseline and at least five machine-learning models, tune them with cross-validation, and test them on a held-out set.
- Compare the models with several metrics, with emphasis on recall, because missing a sick patient is more costly than a false alarm.
- Identify the most important features and provide a prediction tool for new patients.

## 2. Target variable and problem type

- **Target:** `heart_disease` (1 = disease, 0 = no disease)
- **Type:** supervised binary classification

## 3. Dataset

- **Source:** [TO BE FILLED: add the original Kaggle/UCI/other link before submission]
- **Rows:** 100,000 (no exact duplicates, no missing values)
- **Input features:** 25 (17 numeric, 8 categorical), target not counted
- **Class balance:** 53.9% no disease, 46.1% disease (imbalance ratio 1.17)

> **Note:** The file name contains "2026", the target is 46% positive, and there are no missing values. Real clinical data is rarely this clean, so the dataset may be synthetic. This should be stated in the report.

| Group | Features |
|---|---|
| Demographics | `age` (29–80), `sex`, `region`, `income_level` |
| Lifestyle | `bmi`, `smoking_status`, `alcohol_intake`, `physical_activity`, `diet_quality`, `sleep_hours`, `stress_level` |
| Medical history (0/1) | `diabetes`, `hypertension`, `family_history`, `previous_heart_event` |
| Clinical measurements | `resting_bp`, `cholesterol`, `fasting_blood_sugar`, `max_heart_rate`, `resting_ecg`, `exercise_angina`, `st_depression`, `st_slope`, `avg_resting_hr`, `hrv_score` |

## 4. Project questions and answers

1. **Can personal, lifestyle and clinical information predict heart disease?**
   Yes. Every trained model beats the majority-class baseline (ROC-AUC 0.50). The best models reach ROC-AUC ≈ 0.856 and accuracy ≈ 77% on the test set.
2. **Which model performs best?**
   Linear SVM has the highest ROC-AUC (0.8559), but Logistic Regression (0.8558) and XGBoost (0.8540) are essentially tied. Differences of this size are within noise. Logistic Regression is the simplest and was used for the frontend because it can run in a browser.
3. **Which features are most important?**
   Age is by far the strongest. It is followed by hypertension, ST slope, ST depression, stress level, resting ECG and exercise-induced angina (see Section 7).

## 5. Methodology

**Preprocessing**
- Exact duplicate rows are removed before splitting (none were found).
- Numeric features are standardised (`StandardScaler`). Categorical features are one-hot encoded.
- Outliers are reported with the IQR rule and kept, because the values fall within plausible clinical ranges.
- Scaling and encoding are placed inside each scikit-learn `Pipeline`, so they are fitted only on training folds. This prevents data leakage.

**Split:** stratified 70% train (70,000 rows) / 30% test (30,000 rows). Stratification keeps the class ratio the same in both sets.

**Models**

| Model | Why it was chosen | Tuning (3-fold CV on training data, ROC-AUC) |
|---|---|---|
| Baseline (majority class) | Reference point for every other model | none |
| Logistic Regression | Simple, interpretable linear model | `C` ∈ {0.01, 0.1, 1, 10} → best `C = 1` (CV 0.8531) |
| Decision Tree | Non-linear, interpretable | `max_depth`, `min_samples_leaf` → best `max_depth = 8`, `min_samples_leaf = 50` (CV 0.8061) |
| Random Forest | Ensemble of trees | 8 random configurations → best 200 trees, `min_samples_leaf = 10`, `max_features = sqrt` (CV 0.8419) |
| Linear SVM | Margin-based linear classifier. An RBF SVC on 70k rows is too slow | `C` ∈ {0.01, 0.1, 1} → best `C = 0.1` (CV 0.8531) |
| K-Nearest Neighbours | Distance-based, non-parametric | `k` ∈ {15, 31, 51} → best `k = 51` (CV 0.8334) |
| XGBoost | Gradient boosting, usually strong on tabular data | 10 random configurations → best 600 trees, depth 4, learning rate 0.03 (CV 0.8501) |

Class imbalance is handled with `class_weight="balanced"` for the linear, tree and forest models, and with `scale_pos_weight` for XGBoost.

**Evaluation:** every model is evaluated once on the test set with accuracy, precision, recall, specificity, F1, ROC-AUC and PR-AUC, plus confusion matrices, ROC and PR curves.

**Environment:** Python 3.13, pandas, NumPy, scikit-learn 1.9, XGBoost 3.4, seaborn, matplotlib.

## 6. Results (test set, 30,000 rows)

| Model | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| Baseline (majority class) | 0.5392 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.5000 | 0.4608 |
| Logistic Regression | 0.7731 | 0.7484 | 0.7647 | 0.7803 | 0.7565 | 0.8558 | 0.8385 |
| Decision Tree | 0.7403 | 0.7111 | 0.7351 | 0.7448 | 0.7229 | 0.8158 | 0.7871 |
| Random Forest | 0.7663 | 0.7425 | 0.7547 | 0.7763 | 0.7485 | 0.8460 | 0.8253 |
| **Linear SVM** | **0.7732** | 0.7494 | 0.7631 | 0.7819 | 0.7562 | **0.8559** | **0.8386** |
| K-Nearest Neighbours | 0.7594 | 0.7707 | 0.6804 | 0.8270 | 0.7227 | 0.8364 | 0.8089 |
| XGBoost | 0.7736 | 0.7492 | 0.7648 | 0.7811 | 0.7569 | 0.8540 | 0.8361 |

**Interpretation**
- The majority-class baseline gets 54% accuracy but never finds a sick patient (recall 0). The models improve on it substantially.
- Linear SVM, Logistic Regression and XGBoost are nearly identical. The simple linear models are about as good as the more complex ones, which suggests the signal is mostly additive.
- Decision Tree is the weakest model, probably because it is too shallow to capture the patterns that the linear and boosted models find.
- K-Nearest Neighbours has the highest precision but the lowest recall (0.68). It misses more sick patients, which is the costly error in this problem.

## 7. Feature importance

Permutation importance for the best model (Linear SVM). Values show the drop in ROC-AUC when a feature is shuffled.

| Rank | Feature | Importance |
|---|---|---|
| 1 | age | 0.0657 |
| 2 | hypertension | 0.0134 |
| 3 | st_slope | 0.0120 |
| 4 | st_depression | 0.0119 |
| 5 | stress_level | 0.0103 |
| 6 | resting_ecg | 0.0087 |
| 7 | exercise_angina | 0.0078 |
| 8 | family_history | 0.0064 |
| 9 | sex | 0.0059 |
| 10 | smoking_status | 0.0056 |

The correlation analysis (notebook Step 2) agrees: age (r = 0.46), hypertension (0.34), ST depression (0.33), resting blood pressure (0.32), and max heart rate (−0.32) are the strongest linear correlates of the target.

## 8. Limitations and future work

- **Dataset origin:** the source is not verified and the data may be synthetic (see Section 3).
- **Cross-sectional data:** the model shows association, not causation.
- **Threshold:** predictions use the default 0.5 threshold. Lowering it would increase recall at the cost of precision. This is a useful next step.
- **Linear SVM is not browser-ready:** it has no probability output, so the frontend uses Logistic Regression, whose ROC-AUC is almost identical.
- **Single split:** results come from one 70/30 split and one random seed. Repeated cross-validation or external validation would give stronger evidence.
- **Future improvements:** threshold tuning for recall, calibrated probabilities, SHAP explanations, a larger real-world dataset, and external validation.

## 9. How to run

**Notebook**
1. Install the libraries: `pip install numpy pandas matplotlib seaborn scikit-learn xgboost jupyter`
2. Open `ML_Project.ipynb` in Jupyter and run the 5 cells in order.
3. Step 5 writes the trained Logistic Regression parameters into `index.html`. Set `RUN_INTERACTIVE = True` to enter a patient's values yourself.

**Frontend**
1. Double-click `index.html`, or open it in any modern browser.
2. Fill in the form, or click one of the sample buttons, and press **Predict**.
3. Invalid inputs (out-of-range numbers or empty fields) are flagged under the field and no prediction is shown.

The frontend is for education and is not a medical diagnosis.

## 10. References

[TO BE FILLED: at least 15 verifiable scholarly references in IEEE style, with DOIs. None are included here because they have not been checked against a source. Do not submit fabricated references.]
