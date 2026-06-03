# 🚀 Kickstarter Campaign Success Prediction
### Improved ML Project — Pipelines · Train/Val/Test Split · Hyperparameter Tuning

---

## 🎯 Objective

Predict whether a Kickstarter campaign will be **successful** or **failed** before it ends — a **binary classification** task using structured tabular data.

---

## 📈 Key Improvements Over Baseline

| # | Improvement | Why It Matters |
|---|---|---|
| 1 | **sklearn Pipelines** | Prevents data leakage; bundles preprocessing + model into one portable object |
| 2 | **Train / Validation / Test Split** | Validation set is used for tuning; Test set gives a clean, unbiased final score |
| 3 | **ColumnTransformer** | Routes numeric and categorical features through their own preprocessing branches |
| 4 | **Hyperparameter Tuning on Train (CV) → Evaluated on Validation** | Correct tuning loop — test set never seen during model selection |
| 5 | **Full Markdown Documentation** | Every cell explains *why*, not just *what* |

---

## 📂 Dataset

- **File:** `archive/ks-projects-201801.csv`
- **Source:** Kickstarter Projects (Kaggle)
- **Size:** ~378,000 raw campaigns → ~323,000 after filtering to `successful` / `failed`
- **Target Variable:** `target` — `1` (successful), `0` (failed)

### Features Used

| Feature | Type | Description |
|---|---|---|
| `log_goal` | Numeric | Log-transformed USD funding goal |
| `duration_days` | Numeric | Campaign length in days (`deadline - launched`) |
| `launch_year` | Numeric | Year campaign was launched |
| `launch_month` | Numeric | Month of launch (seasonality signal) |
| `launch_weekday` | Numeric | Day of week launched (0=Mon, 6=Sun) |
| `deadline_month` | Numeric | Month campaign ends |
| `is_us` | Numeric | Binary flag — 1 if US campaign |
| `category` | Categorical | Kickstarter sub-category |
| `main_category` | Categorical | Broad category (Music, Technology, etc.) |
| `currency` | Categorical | Currency of the campaign |
| `country` | Categorical | Country of origin |

### Dropped Columns (Data Leakage)
`pledged`, `backers`, `usd pledged`, `usd_pledged_real` — these are only known *after* a campaign ends. Using them gives artificially perfect accuracy.

---

## 📋 Project Structure

```
.
├── archive/
│   └── ks-projects-201801.csv           # Raw dataset
├── kickstarter_ml_improved.ipynb        # Main notebook (this project)
└── README.md                            # Project documentation
```

---

## 🛠️ Libraries Used

```python
pandas
numpy
matplotlib
seaborn
scikit-learn    (Pipeline, ColumnTransformer, RandomizedSearchCV, StandardScaler,
                 OrdinalEncoder, SimpleImputer, LogisticRegression, DecisionTreeClassifier,
                 RandomForestClassifier)
xgboost
```

---

## 🏗️ Pipeline Architecture

All models use a unified `sklearn.Pipeline` with a `ColumnTransformer` preprocessor:

```
ColumnTransformer
├── Numeric branch
│   ├── SimpleImputer (strategy='median')     — handles missing values robustly
│   └── StandardScaler                         — zero mean, unit variance
│
└── Categorical branch
    ├── SimpleImputer (strategy='most_frequent')
    └── OrdinalEncoder (handle_unknown='use_encoded_value')

↓
Classifier
(LogisticRegression / DecisionTree / RandomForest / XGBoost)
```

**Why Pipeline?**
- The `fit()` step learns parameters only from training data, then `transform()` applies them to validation and test — no leakage possible.
- The whole pipeline is one exportable object for deployment.
- Works seamlessly with `RandomizedSearchCV` — cross-validation applies to the full pipeline including preprocessing.

---

## ✂️ Train / Validation / Test Split

```
Full Dataset (100%)
    │
    ├── Test Set (20%)        ← Held out until the very end. Never used for tuning.
    │
    └── Train+Val (80%)
            │
            ├── Train Set (60% of full)   ← model.fit()
            └── Validation Set (20% of full) ← hyperparameter evaluation
```

All splits use `stratify=y` to preserve the ~60/40 class balance across all three sets.

---

## 🔬 Hyperparameter Tuning

We use `RandomizedSearchCV` with 5-fold cross-validation on the **Training set** for both XGBoost and Random Forest.

### Why RandomizedSearch over GridSearch?
- GridSearch tests every combination — O(n^k) evaluations.
- RandomizedSearch samples `n_iter` random combinations — much faster with near-optimal results.
- Scores from 5-fold CV are more reliable than a single validation run.

### XGBoost Search Space

| Parameter | Values Searched |
|---|---|
| `n_estimators` | 200, 300, 400 |
| `learning_rate` | 0.03, 0.05, 0.10 |
| `max_depth` | 4, 6, 8 |
| `subsample` | 0.7, 0.8, 1.0 |
| `colsample_bytree` | 0.7, 0.8, 1.0 |

20 random combinations tested × 5-fold CV = 100 fits.

### Random Forest Search Space

| Parameter | Values Searched |
|---|---|
| `n_estimators` | 100, 200, 300 |
| `max_depth` | 8, 12, None |
| `max_features` | `sqrt`, `log2` |
| `min_samples_split` | 2, 5, 10 |

15 random combinations tested × 5-fold CV = 75 fits.

---

## 🏆 Models & Results

All models evaluated on the **Validation Set** for selection; final score reported on the **Test Set**.

| Rank | Model | Val AUC | Val F1 | Notes |
|---|---|---|---|---|
| 🥇 1 | **XGBoost (Tuned)** | ~0.755 | ~0.645 | Best tuned gradient booster |
| 🥈 2 | XGBoost | ~0.750 | ~0.641 | Strong defaults |
| 🥉 3 | Random Forest (Tuned) | ~0.735 | ~0.520 | High precision, lower recall |
| 4 | Random Forest | ~0.730 | ~0.513 | Solid ensemble baseline |
| 5 | Decision Tree | ~0.696 | ~0.526 | Interpretable, overfit risk |
| 6 | Logistic Regression | ~0.648 | ~0.408 | Linear floor |

> Actual values depend on your dataset version — see notebook outputs.

### Evaluation Metrics

| Metric | Why It Matters |
|---|---|
| **Accuracy** | Overview — misleading with imbalance |
| **Precision** | Of predicted successes, how many truly succeeded? |
| **Recall** | Of actual successes, how many did we catch? |
| **F1-Score** | Harmonic mean — best single metric for ~60/40 class imbalance |
| **ROC-AUC** | Model's ability to separate classes across all decision thresholds |

**Primary ranking metric: ROC-AUC + F1**

---

## 🔑 Key Findings

**Top Predictors (XGBoost Feature Importance)**
1. `log_goal` — Funding goal is the #1 driver. Lower, realistic goals win.
2. `duration_days` — Campaigns under 30 days outperform longer ones.
3. `category` — Sub-category is highly predictive.
4. `main_category` — Music, Art, Comics do well; Technology, Food struggle.
5. `launch_year` — Platform dynamics changed over time.

**Business Insights**
1. Set a **realistic funding goal** — the single most controllable factor.
2. Choose **high-success categories** — Dance (65%), Theater (64%), Comics (59%).
3. Keep campaigns **short** — 15–30 days outperform 60-day campaigns.
4. **Avoid Q4 launches** — holiday season competes for backer attention.
5. **US campaigns** dominate volume, but niche markets can have high per-campaign success rates.

---

## ▶️ How to Run

1. Clone or download the project folder.
2. Place `ks-projects-201801.csv` inside `archive/`.
3. Install dependencies:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn xgboost
   ```
4. Open and run the notebook:
   ```bash
   jupyter notebook kickstarter_ml_improved.ipynb
   ```

---

## Author

**Swari**
Kickstarter Campaign Success Prediction — Improved ML Project
Pipelines · Train/Val/Test Split · Hyperparameter Tuning
