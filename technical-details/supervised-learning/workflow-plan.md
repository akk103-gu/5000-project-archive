# Supervised Learning Workflow Plan

## Overview
This document outlines the workflow for implementing supervised learning models to explore how family leave policies predict attitudes toward women across countries. The analysis uses **raw policy variables as features** and both **PC-based and individual attitude measures as targets**.

## Research Question

**Can family leave policies predict attitudes toward women?**

Specifically: 
- Do countries with more generous family leave policies tend to have more progressive attitudes (PC1)?
- Which specific attitudes are most strongly predicted by policies?
- Which policies are the strongest predictors?

---

## Data Sources

### Input Data Files
1. **Policy Data** (FEATURES): `data/processed-data/policy/policy_merged.csv`
   - 15 policy variables:
     - **Continuous (5)**: `mtlv_min_amt`, `mtlv_pdr`, `mtlv_pre_max_dur`, `mtlv_tencont_months`, `paid_paternity`
     - **Binary (10)**: `mtlv_ten_any`, `gvt_subsidized`, `dismissal_prohibited`, `dadstoo`, `maternal_part`, `maternal_ag`, `maternal_dom`, `maternal_self`, `mat_bfeed_6mon`, `breastfeed_duration`
   - All 15 raw variables will be used as predictors
   
2. **Attitudes Data** (TARGETS): `data/processed-data/attitudes/world-values-survey/wvs_clean.csv`
   - 66 countries
   - 11 attitude variables: `political_leader`, `university_edu`, `business_leader`, `housewife_fulfilling`, `jobs_scarce_2`, `income_problem`, `womens_movement`, `womens_group_R`, `wife_violence`, `political_opportunities`, `women_democracy`
   - Already cleaned and processed

3. **Pre-computed PCA Results** (from dimensionality reduction notebooks):
   - **Attitude PCA** (from dim-red-attitudes.ipynb): PC1 (42.8%), PC2 (16.3%), PC3 (13.2%)
   - PC scores will be extracted for use as targets

---

## Analysis Structure

### Part A: PC-Based Targets (Primary Analysis)
Uses attitude principal components as targets - more robust, captures main dimensions:

- **Task A1**: Policies → Attitude PC1
  - **A1a (Regression)**: Predict continuous PC1 score
  - **A1b (Binary)**: Classify Progressive vs Conservative
  - **A1c (Multiclass)**: Classify Conservative/Moderate/Progressive
  - **Why PC1**: Represents general progressive/conservative dimension (42.8% variance) - most important
  
- **Task A2**: Policies → Attitude PC2 (Regression only) [EXPLORATORY]
  - PC2 = second dimension (16.3% variance)
  - From your loadings: political rights vs domesticity dimension
  
- **Task A3**: Policies → Attitude PC3 (Regression only) [EXPLORATORY]
  - PC3 = third dimension (13.2% variance)
  - Captures additional attitude facets

### Part B: Individual Attitude Variables (Secondary Analysis)
Uses raw attitude variables as targets - more specific, shows which exact beliefs policies predict:

- **Task B**: Policies → Each of 11 Attitude Variables (11 Regression Models)
  - One model per attitude variable
  - Compare R² across attitudes to identify which are most predictable
  - Provides concrete, interpretable findings for specific beliefs

---

## Workflow Structure

### Part 1: Data Preparation

#### Step 1.1: Load and Merge Datasets
```python
# Load policy data
policy_df = pd.read_csv("data/processed-data/policy/policy_merged.csv")
# Keep: country + 15 policy variables
# Drop: ISO2, ISO3, Unnamed: 0 (if present)

# Load attitudes data
wvs_df = pd.read_csv("data/processed-data/attitudes/world-values-survey/wvs_clean.csv")
# Keep: country + 11 attitude variables

# Merge datasets
merged = policy_df.merge(wvs_df, on='country', how='inner')
# Inner join: only countries with BOTH datasets
# Check sample size: merged.shape (expect ~40-50 countries)
# Verify: merged.isna().sum() to check for missing values
```

#### Step 1.2: Extract Attitude PC Scores for Merged Countries
```python
# Re-run PCA from dim-red-attitudes.ipynb on merged countries only

# Prepare attitude variables
attitude_vars = ['political_leader', 'university_edu', 'business_leader', 
                 'housewife_fulfilling', 'jobs_scarce_2', 'income_problem',
                 'womens_movement', 'womens_group_R', 'wife_violence',
                 'political_opportunities', 'women_democracy']
wvs_data = merged[attitude_vars]

# Standardize (same as in dim-red notebook)
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
wvs_standardized = scaler.fit_transform(wvs_data)

# Run PCA
from sklearn.decomposition import PCA
pca = PCA()
wvs_pca = pca.fit_transform(wvs_standardized)

# Verify explained variance matches original analysis
print(pca.explained_variance_ratio_[:3])  # Should be ~[0.428, 0.163, 0.132]

# Extract PC scores
merged['attitude_pc1'] = wvs_pca[:, 0]  # 42.8% variance
merged['attitude_pc2'] = wvs_pca[:, 1]  # 16.3% variance
merged['attitude_pc3'] = wvs_pca[:, 2]  # 13.2% variance

# Display summary
print("Attitude PC1 range:", merged['attitude_pc1'].min(), "to", merged['attitude_pc1'].max())
```

#### Step 1.3: Create Derived Targets
```python
# BINARY TARGET: Progressive (1) vs Conservative (0)
median_pc1 = merged['attitude_pc1'].median()
merged['attitude_binary'] = (merged['attitude_pc1'] > median_pc1).astype(int)
print("Binary class distribution:\n", merged['attitude_binary'].value_counts())
# Should be approximately 50/50

# MULTICLASS TARGET: Conservative (0) / Moderate (1) / Progressive (2)
merged['attitude_multiclass'] = pd.qcut(merged['attitude_pc1'], 
                                         q=3, 
                                         labels=[0, 1, 2])
print("Multiclass distribution:\n", merged['attitude_multiclass'].value_counts())
# Should be approximately 33/33/33

# Summary of all targets
print("\nTarget variables created:")
print("- Continuous: attitude_pc1, attitude_pc2, attitude_pc3")
print("- Binary: attitude_binary")
print("- Multiclass: attitude_multiclass")
print("- Individual attitudes:", attitude_vars)
```

#### Step 1.4: Define Feature Set
```python
# FEATURES: All 15 raw policy variables
policy_features = [
    # Continuous (5)
    'mtlv_min_amt', 'mtlv_pdr', 'mtlv_pre_max_dur', 
    'mtlv_tencont_months', 'paid_paternity',
    # Binary (10)
    'mtlv_ten_any', 'gvt_subsidized', 'dismissal_prohibited',
    'dadstoo', 'maternal_part', 'maternal_ag', 'maternal_dom', 
    'maternal_self', 'mat_bfeed_6mon', 'breastfeed_duration'
]

# Extract feature matrix
X = merged[policy_features]
print("Feature matrix shape:", X.shape)  # Should be (n_countries, 15)

# NOTE: Standardization will be done INSIDE CV loop to prevent data leakage
# Never fit scaler on test data!
```

---

### Part 2: Cross-Validation Strategy

```python
# PRIMARY STRATEGY: K-Fold Cross-Validation
from sklearn.model_selection import KFold, StratifiedKFold

# For regression tasks (continuous targets)
cv_reg = KFold(n_splits=5, shuffle=True, random_state=42)

# For classification tasks (binary/multiclass targets)
cv_clf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Why not train_test_split?
# - With ~40-50 countries, 80/20 split = only 8-10 test samples
# - Unreliable performance estimates
# - CV uses all data and provides stability assessment (mean ± std)

# Why 5 folds?
# - Each fold has ~8-10 countries in test set
# - Good balance between computational cost and reliability
# - Each country used for testing exactly once
```

---

### Part 3: Model Selection

#### For Regression Tasks
```python
# Models to train for each continuous target:

# 1. Linear Regression (BASELINE)
from sklearn.linear_model import LinearRegression
lr = LinearRegression()

# 2. Ridge Regression (RECOMMENDED - handles multicollinearity)
from sklearn.linear_model import Ridge, RidgeCV
# Use RidgeCV for automatic alpha selection
alphas = [0.01, 0.1, 1, 10, 100, 1000]
ridge = RidgeCV(alphas=alphas, cv=5)

# 3. Lasso Regression (feature selection)
from sklearn.linear_model import Lasso, LassoCV
# Lasso sets some coefficients to exactly 0
alphas_lasso = [0.001, 0.01, 0.1, 1, 10]
lasso = LassoCV(alphas=alphas_lasso, cv=5, max_iter=10000)

# 4. Random Forest Regressor (non-linear)
from sklearn.ensemble import RandomForestRegressor
rf_reg = RandomForestRegressor(n_estimators=100, max_depth=5, 
                                min_samples_split=5, random_state=42)

# Evaluation metrics:
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
# Report: R², RMSE, MAE
```

#### For Classification Tasks
```python
# Models for binary and multiclass:

# 1. Logistic Regression (BASELINE)
from sklearn.linear_model import LogisticRegression
logreg = LogisticRegression(max_iter=1000, random_state=42)

# 2. Ridge Logistic Regression (RECOMMENDED)
ridge_log = LogisticRegression(penalty='l2', C=1.0, max_iter=1000, random_state=42)
# Tune C with GridSearchCV: [0.01, 0.1, 1, 10, 100]

# 3. Lasso Logistic Regression (feature selection)
lasso_log = LogisticRegression(penalty='l1', solver='liblinear', 
                                C=1.0, random_state=42)

# 4. Random Forest Classifier (non-linear)
from sklearn.ensemble import RandomForestClassifier
rf_clf = RandomForestClassifier(n_estimators=100, max_depth=5,
                                 min_samples_split=5, random_state=42)

# For multiclass: add multi_class='multinomial' to LogisticRegression
multinomial = LogisticRegression(multi_class='multinomial', solver='lbfgs',
                                  max_iter=1000, random_state=42)

# Evaluation metrics:
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, confusion_matrix
# Report: Accuracy, Precision, Recall, F1, ROC-AUC
```

---

## PART A: PC-BASED TARGETS (PRIMARY ANALYSIS)

### Task A1a: Policies → Attitude PC1 (REGRESSION)

**Goal**: Predict continuous attitude PC1 score from policy variables

```python
# Setup
X = merged[policy_features]
y = merged['attitude_pc1']

# Create pipeline with standardization
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Model 1: Linear Regression
lr_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('lr', LinearRegression())
])

# Cross-validation
from sklearn.model_selection import cross_val_score
r2_scores = cross_val_score(lr_pipeline, X, y, cv=cv_reg, scoring='r2')
rmse_scores = -cross_val_score(lr_pipeline, X, y, cv=cv_reg, 
                                scoring='neg_root_mean_squared_error')

print("Linear Regression Results:")
print(f"  R² = {r2_scores.mean():.3f} ± {r2_scores.std():.3f}")
print(f"  RMSE = {rmse_scores.mean():.3f} ± {rmse_scores.std():.3f}")

# Model 2: Ridge Regression (RECOMMENDED)
ridge_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('ridge', RidgeCV(alphas=[0.01, 0.1, 1, 10, 100, 1000], cv=5))
])

r2_ridge = cross_val_score(ridge_pipeline, X, y, cv=cv_reg, scoring='r2')
rmse_ridge = -cross_val_score(ridge_pipeline, X, y, cv=cv_reg,
                               scoring='neg_root_mean_squared_error')

print("Ridge Regression Results:")
print(f"  R² = {r2_ridge.mean():.3f} ± {r2_ridge.std():.3f}")
print(f"  RMSE = {rmse_ridge.mean():.3f} ± {rmse_ridge.std():.3f}")

# Fit final model on all data to examine coefficients
ridge_pipeline.fit(X, y)
best_alpha = ridge_pipeline.named_steps['ridge'].alpha_
print(f"  Best alpha: {best_alpha}")

# Extract feature importance (coefficients)
coefficients = ridge_pipeline.named_steps['ridge'].coef_
feature_importance = pd.DataFrame({
    'feature': policy_features,
    'coefficient': coefficients
}).sort_values('coefficient', key=abs, ascending=False)

print("\nTop 5 Policy Predictors of Attitude PC1:")
print(feature_importance.head())

# Model 3: Lasso (for comparison and feature selection)
lasso_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('lasso', LassoCV(alphas=[0.001, 0.01, 0.1, 1, 10], cv=5, max_iter=10000))
])

r2_lasso = cross_val_score(lasso_pipeline, X, y, cv=cv_reg, scoring='r2')
print(f"\nLasso Regression R² = {r2_lasso.mean():.3f} ± {r2_lasso.std():.3f}")

# Fit to see which features have non-zero coefficients
lasso_pipeline.fit(X, y)
lasso_coefs = pd.DataFrame({
    'feature': policy_features,
    'coefficient': lasso_pipeline.named_steps['lasso'].coef_
})
print("\nFeatures selected by Lasso (non-zero coefficients):")
print(lasso_coefs[lasso_coefs['coefficient'] != 0])

# Model 4: Random Forest (check for non-linear effects)
rf_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('rf', RandomForestRegressor(n_estimators=100, max_depth=5, 
                                  min_samples_split=5, random_state=42))
])

r2_rf = cross_val_score(rf_pipeline, X, y, cv=cv_reg, scoring='r2')
print(f"\nRandom Forest R² = {r2_rf.mean():.3f} ± {r2_rf.std():.3f}")

# Compare all models
comparison = pd.DataFrame({
    'Model': ['Linear', 'Ridge', 'Lasso', 'Random Forest'],
    'Mean R²': [r2_scores.mean(), r2_ridge.mean(), r2_lasso.mean(), r2_rf.mean()],
    'Std R²': [r2_scores.std(), r2_ridge.std(), r2_lasso.std(), r2_rf.std()]
})
print("\nModel Comparison:")
print(comparison)

# Visualization 1: Predicted vs Actual
from sklearn.model_selection import cross_val_predict
y_pred = cross_val_predict(ridge_pipeline, X, y, cv=cv_reg)

plt.figure(figsize=(8, 6))
plt.scatter(y, y_pred, alpha=0.6)
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
plt.xlabel('Actual Attitude PC1')
plt.ylabel('Predicted Attitude PC1')
plt.title(f'Policies → Attitude PC1 (R² = {r2_ridge.mean():.3f})')
plt.grid(True, alpha=0.3)

# Add country labels for outliers
residuals = y - y_pred
for idx in residuals.abs().nlargest(3).index:
    plt.annotate(merged.loc[idx, 'country'], 
                 (y.iloc[idx], y_pred[idx]),
                 fontsize=8)
plt.show()

# Visualization 2: Feature Importance
plt.figure(figsize=(10, 6))
top_features = feature_importance.head(10)
plt.barh(top_features['feature'], top_features['coefficient'])
plt.xlabel('Coefficient (Impact on Attitude PC1)')
plt.title('Top 10 Policy Predictors of Attitude PC1')
plt.tight_layout()
plt.show()
```

**Key Outputs**:
- R² value: % of attitude variance explained by policies
- RMSE: Average prediction error
- Feature coefficients: Which policies predict progressive attitudes
- Predicted vs actual plot: How well model fits
- Outlier countries: Which don't fit the pattern

---

### Task A1b: Policies → Attitude PC1 (BINARY CLASSIFICATION)

**Goal**: Classify countries as Progressive (1) or Conservative (0) based on policies

```python
# Setup
X = merged[policy_features]
y = merged['attitude_binary']

# Check class balance
print("Class distribution:", y.value_counts())

# Model 1: Logistic Regression
logreg_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('logreg', LogisticRegression(max_iter=1000, random_state=42))
])

# Cross-validation with multiple metrics
from sklearn.model_selection import cross_validate
scoring = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
cv_results = cross_validate(logreg_pipeline, X, y, cv=cv_clf, scoring=scoring)

print("Logistic Regression Results:")
for metric in scoring:
    scores = cv_results[f'test_{metric}']
    print(f"  {metric}: {scores.mean():.3f} ± {scores.std():.3f}")

# Model 2: Ridge Logistic Regression (tune C)
from sklearn.model_selection import GridSearchCV
ridge_log_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('logreg', LogisticRegression(penalty='l2', max_iter=1000, random_state=42))
])

param_grid = {'logreg__C': [0.01, 0.1, 1, 10, 100]}
grid_search = GridSearchCV(ridge_log_pipeline, param_grid, cv=5, scoring='roc_auc')
grid_search.fit(X, y)

print(f"\nBest C for Ridge Logistic: {grid_search.best_params_['logreg__C']}")
print(f"Best ROC-AUC: {grid_search.best_score_:.3f}")

# Model 3: Random Forest Classifier
rf_clf_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('rf', RandomForestClassifier(n_estimators=100, max_depth=5,
                                   min_samples_split=5, random_state=42))
])

rf_scores = cross_validate(rf_clf_pipeline, X, y, cv=cv_clf, scoring=scoring)
print("\nRandom Forest Results:")
for metric in scoring:
    scores = rf_scores[f'test_{metric}']
    print(f"  {metric}: {scores.mean():.3f} ± {scores.std():.3f}")

# Confusion Matrix
from sklearn.metrics import confusion_matrix
y_pred = cross_val_predict(logreg_pipeline, X, y, cv=cv_clf)
cm = confusion_matrix(y, y_pred)

print("\nConfusion Matrix:")
print("              Predicted")
print("           Conservative  Progressive")
print(f"Conservative    {cm[0,0]:3d}        {cm[0,1]:3d}")
print(f"Progressive     {cm[1,0]:3d}        {cm[1,1]:3d}")

# Feature importance (odds ratios)
logreg_pipeline.fit(X, y)
coefficients = logreg_pipeline.named_steps['logreg'].coef_[0]
odds_ratios = np.exp(coefficients)

feature_importance_clf = pd.DataFrame({
    'feature': policy_features,
    'coefficient': coefficients,
    'odds_ratio': odds_ratios
}).sort_values('coefficient', key=abs, ascending=False)

print("\nTop 5 Policies (by odds ratio):")
print(feature_importance_clf.head())

# Visualization: ROC Curve
from sklearn.metrics import roc_curve, auc
y_proba = cross_val_predict(logreg_pipeline, X, y, cv=cv_clf, method='predict_proba')[:, 1]
fpr, tpr, _ = roc_curve(y, y_proba)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f'ROC curve (AUC = {roc_auc:.3f})')
plt.plot([0, 1], [0, 1], 'k--', label='Random classifier')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve: Policies → Progressive/Conservative Classification')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()
```

**Key Outputs**:
- Accuracy: % of countries correctly classified
- ROC-AUC: Discrimination ability (0.5=random, 1.0=perfect)
- Confusion matrix: Types of errors made
- Odds ratios: How policies affect probability of being progressive

---

### Task A1c: Policies → Attitude PC1 (MULTICLASS CLASSIFICATION)

**Goal**: Classify countries as Conservative (0), Moderate (1), or Progressive (2)

```python
# Setup
X = merged[policy_features]
y = merged['attitude_multiclass']

# Check class balance
print("Class distribution:\n", y.value_counts())

# Model: Multinomial Logistic Regression
multinomial_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('logreg', LogisticRegression(multi_class='multinomial', solver='lbfgs',
                                   max_iter=1000, random_state=42))
])

# Cross-validation
scoring = ['accuracy', 'f1_macro', 'f1_weighted']
cv_results = cross_validate(multinomial_pipeline, X, y, cv=cv_clf, scoring=scoring)

print("Multinomial Logistic Regression Results:")
for metric in scoring:
    scores = cv_results[f'test_{metric}']
    print(f"  {metric}: {scores.mean():.3f} ± {scores.std():.3f}")

# Random Forest for comparison
rf_multi_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('rf', RandomForestClassifier(n_estimators=100, max_depth=5,
                                   min_samples_split=5, random_state=42))
])

rf_scores = cross_validate(rf_multi_pipeline, X, y, cv=cv_clf, scoring=scoring)
print("\nRandom Forest Results:")
for metric in scoring:
    scores = rf_scores[f'test_{metric}']
    print(f"  {metric}: {scores.mean():.3f} ± {scores.std():.3f}")

# Confusion Matrix (3x3)
y_pred = cross_val_predict(multinomial_pipeline, X, y, cv=cv_clf)
cm = confusion_matrix(y, y_pred)

print("\nConfusion Matrix:")
print("                 Predicted")
print("           Conservative  Moderate  Progressive")
print(f"Conservative    {cm[0,0]:3d}        {cm[0,1]:3d}       {cm[0,2]:3d}")
print(f"Moderate        {cm[1,0]:3d}        {cm[1,1]:3d}       {cm[1,2]:3d}")
print(f"Progressive     {cm[2,0]:3d}        {cm[2,1]:3d}       {cm[2,2]:3d}")

# Per-class metrics
from sklearn.metrics import classification_report
print("\nPer-Class Performance:")
print(classification_report(y, y_pred, 
                           target_names=['Conservative', 'Moderate', 'Progressive']))

# Visualization: Confusion Matrix Heatmap
import seaborn as sns
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Conservative', 'Moderate', 'Progressive'],
            yticklabels=['Conservative', 'Moderate', 'Progressive'])
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.title('Confusion Matrix: Multiclass Attitude Classification')
plt.show()
```

**Key Insight**: Expect "Moderate" class to have lowest F1 score - it's between the extremes and hardest to predict. This suggests attitudes exist on a continuum rather than discrete categories.

---

### Task A2: Policies → Attitude PC2 (REGRESSION)

**Goal**: Explore if policies predict the second attitude dimension (political rights vs domesticity)

```python
# Setup
X = merged[policy_features]
y = merged['attitude_pc2']

# Use Ridge Regression (best performer from A1a)
ridge_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('ridge', RidgeCV(alphas=[0.01, 0.1, 1, 10, 100, 1000], cv=5))
])

# Cross-validation
r2_scores = cross_val_score(ridge_pipeline, X, y, cv=cv_reg, scoring='r2')
print(f"Policies → Attitude PC2: R² = {r2_scores.mean():.3f} ± {r2_scores.std():.3f}")

# Fit and examine coefficients
ridge_pipeline.fit(X, y)
coefficients = pd.DataFrame({
    'feature': policy_features,
    'coefficient': ridge_pipeline.named_steps['ridge'].coef_
}).sort_values('coefficient', key=abs, ascending=False)

print("\nTop 5 Policies Predicting PC2:")
print(coefficients.head())

# Compare to PC1 results
# Question: Are the same policies important, or different ones?
```

---

### Task A3: Policies → Attitude PC3 (REGRESSION)

**Goal**: Explore if policies predict the third attitude dimension

```python
# Setup
X = merged[policy_features]
y = merged['attitude_pc3']

# Ridge Regression
ridge_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('ridge', RidgeCV(alphas=[0.01, 0.1, 1, 10, 100, 1000], cv=5))
])

r2_scores = cross_val_score(ridge_pipeline, X, y, cv=cv_reg, scoring='r2')
print(f"Policies → Attitude PC3: R² = {r2_scores.mean():.3f} ± {r2_scores.std():.3f}")

# Summary across all PCs
print("\nSummary: How well do policies predict each attitude dimension?")
print("PC1 (42.8% variance): R² = [insert from A1a]")
print("PC2 (16.3% variance): R² = [insert from A2]")
print("PC3 (13.2% variance): R² = [insert from A3]")
print("\nInterpretation: Does PC1 (general dimension) have highest R²?")
```

---

## PART B: INDIVIDUAL ATTITUDE VARIABLES (SECONDARY ANALYSIS)

### Task B: Policies → Each Individual Attitude (11 REGRESSIONS)

**Goal**: Identify which specific attitudes are most predictable from policies

```python
# Setup
X = merged[policy_features]

# List of 11 attitude variables
attitude_vars = ['political_leader', 'university_edu', 'business_leader', 
                 'housewife_fulfilling', 'jobs_scarce_2', 'income_problem',
                 'womens_movement', 'womens_group_R', 'wife_violence',
                 'political_opportunities', 'women_democracy']

# Store results
results = []

# Loop through each attitude variable
for attitude in attitude_vars:
    y = merged[attitude]
    
    # Ridge Regression
    ridge_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('ridge', RidgeCV(alphas=[0.01, 0.1, 1, 10, 100, 1000], cv=5))
    ])
    
    # Cross-validation
    r2_scores = cross_val_score(ridge_pipeline, X, y, cv=cv_reg, scoring='r2')
    rmse_scores = -cross_val_score(ridge_pipeline, X, y, cv=cv_reg,
                                    scoring='neg_root_mean_squared_error')
    
    # Fit to get top predictor
    ridge_pipeline.fit(X, y)
    coefficients = ridge_pipeline.named_steps['ridge'].coef_
    top_feature_idx = np.argmax(np.abs(coefficients))
    top_feature = policy_features[top_feature_idx]
    top_coef = coefficients[top_feature_idx]
    
    # Store results
    results.append({
        'attitude': attitude,
        'mean_r2': r2_scores.mean(),
        'std_r2': r2_scores.std(),
        'mean_rmse': rmse_scores.mean(),
        'top_predictor': top_feature,
        'top_coef': top_coef
    })

# Create results dataframe
results_df = pd.DataFrame(results).sort_values('mean_r2', ascending=False)

print("Policies → Individual Attitudes (sorted by R²):")
print(results_df)

# Visualization: R² for each attitude
plt.figure(figsize=(12, 6))
plt.barh(results_df['attitude'], results_df['mean_r2'])
plt.xlabel('R² (Variance Explained)')
plt.title('How Well Do Policies Predict Each Specific Attitude?')
plt.axvline(results_df['mean_r2'].mean(), color='r', linestyle='--', 
            label=f'Average R² = {results_df["mean_r2"].mean():.3f}')
plt.legend()
plt.tight_layout()
plt.show()

# Key questions to answer:
# 1. Which attitudes are MOST predictable from policies? (top 3)
# 2. Which attitudes are LEAST predictable? (bottom 3)
# 3. How does average R² compare to PC1 R²?
# 4. Do economic attitudes predict better than political attitudes?

# Detailed analysis of top 3 most predictable attitudes
print("\n=== DETAILED ANALYSIS: TOP 3 MOST PREDICTABLE ATTITUDES ===")
for i, row in results_df.head(3).iterrows():
    attitude = row['attitude']
    print(f"\n{attitude} (R² = {row['mean_r2']:.3f}):")
    
    # Re-fit to get all coefficients
    y = merged[attitude]
    ridge_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('ridge', RidgeCV(alphas=[0.01, 0.1, 1, 10, 100, 1000], cv=5))
    ])
    ridge_pipeline.fit(X, y)
    
    # Get top 5 predictors
    coefficients = pd.DataFrame({
        'policy': policy_features,
        'coefficient': ridge_pipeline.named_steps['ridge'].coef_
    }).sort_values('coefficient', key=abs, ascending=False)
    
    print("  Top 5 policy predictors:")
    for j, (_, policy_row) in enumerate(coefficients.head(5).iterrows(), 1):
        print(f"    {j}. {policy_row['policy']}: {policy_row['coefficient']:.4f}")
```

**Key Outputs**:
- Ranking of attitudes by predictability (R²)
- Top policy predictor for each attitude
- Comparison: which attitudes are most vs least explained by policies
- Insight: economic attitudes vs political attitudes vs domestic attitudes

---

## Part 5: Overall Comparison and Synthesis

### Compare All Tasks

```python
# Create master summary table

summary = pd.DataFrame({
    'Task': [
        'PC1 - Regression',
        'PC1 - Binary Classification',
        'PC1 - Multiclass Classification',
        'PC2 - Regression',
        'PC3 - Regression',
        'Individual Attitudes (average)'
    ],
    'Performance Metric': [
        f'R² = {r2_pc1:.3f}',  # from A1a
        f'Accuracy = {acc_binary:.3f}',  # from A1b
        f'Accuracy = {acc_multi:.3f}',  # from A1c
        f'R² = {r2_pc2:.3f}',  # from A2
        f'R² = {r2_pc3:.3f}',  # from A3
        f'R² = {results_df["mean_r2"].mean():.3f}'  # from B
    ],
    'Key Finding': [
        'insert key insight',
        'insert key insight',
        'insert key insight',
        'insert key insight',
        'insert key insight',
        'insert key insight'
    ]
})

print(summary)

# Visualization: Performance across tasks
# Create appropriate visualization comparing R² or accuracy across tasks
```

### Identify Top Policy Predictors Across All Tasks

```python
# Aggregate feature importance across all regression tasks
# Count how many times each policy appears in top 5 across tasks
# Create "consensus ranking" of most important policies

# Example pseudo-code:
# top_policies_counts = {}
# for task in [A1a, A2, A3, B1-B11]:
#     top_5 = get_top_5_features(task)
#     for policy in top_5:
#         top_policies_counts[policy] += 1

# Create visualization of most consistently important policies
```

### Outlier Analysis

```python
# Identify countries that are consistently hard to predict

# For PC1 regression (Task A1a):
y = merged['attitude_pc1']
y_pred = cross_val_predict(best_model_pipeline, X, y, cv=cv_reg)
merged['pc1_residual'] = abs(y - y_pred)

# Sort by residual to find outliers
outliers = merged.nlargest(5, 'pc1_residual')[['country', 'attitude_pc1', 'pc1_residual']]
print("Countries with largest prediction errors (PC1):")
print(outliers)

# For each outlier country, investigate:
# - What are their actual attitudes (PC1 score)?
# - What did model predict?
# - What are their policy characteristics?
# - Why might they not fit the pattern?
#   - Recent social movements?
#   - Top-down policy reform?
#   - Cultural/historical factors?
```

---

## Part 6: Visualization and Reporting

### Key Visualizations to Create

1. **Predicted vs Actual (PC1 Regression)**
   - Scatter plot with diagonal line
   - Label outlier countries
   - Show R² value

2. **Feature Importance Comparison**
   - Side-by-side bar charts: top predictors for PC1, PC2, PC3
   - Identify which policies are consistently important

3. **ROC Curve (Binary Classification)**
   - Show discrimination ability
   - Compare logistic vs random forest

4. **Confusion Matrix (Multiclass)**
   - 3x3 heatmap
   - Shows which classes are confused

5. **R² Comparison Across Attitudes**
   - Bar chart of all 11 attitudes sorted by R²
   - Highlights which specific beliefs are most predictable

6. **Model Performance Summary**
   - Table or chart comparing all tasks
   - Shows which type of prediction works best

---

## Part 7: Interpretation and Discussion

### Questions to Answer

1. **Overall Predictive Power**
   - What % of attitude variance do policies explain? (PC1 R²)
   - Is this weak (<0.3), moderate (0.3-0.5), or strong (>0.5)?
   - Interpretation: What does this tell us about policy-attitude relationship?

2. **Which Policies Matter Most?**
   - Top 3-5 policies across all tasks
   - Do maternity or paternity policies predict better?
   - Do financial (payment rates) or temporal (duration) policies matter more?
   - Are universal (no tenure requirement) or selective policies more predictive?

3. **Which Attitudes Are Most Predictable?**
   - From Task B: Which specific attitudes have highest R²?
   - Are economic attitudes (jobs, income) more predictable than political (leadership)?
   - What does this suggest about policy-attitude mechanisms?

4. **Classification Performance**
   - Can we reliably classify progressive vs conservative countries? (>70% accuracy?)
   - Is "Moderate" a distinct category or just in-between? (confusion matrix)
   - Practical implication: Can policies be used to identify attitudinal regimes?

5. **PC Dimensions**
   - Does PC1 have highest R²? (Should, since it's the main dimension)
   - Do policies predict PC2 or PC3 differently?
   - What does this tell us about which attitude facets relate to policy?

6. **Outlier Countries**
   - Which countries don't fit the pattern?
   - High residuals: More progressive attitudes than policies predict
     - Interpretation: Grassroots progressive movements without institutional support?
   - Low residuals: More conservative attitudes than policies predict
     - Interpretation: Top-down policy reform ahead of cultural change?

7. **Limitations**
   - Small sample size (~40-50 countries)
   - Cross-sectional (can't establish causality)
   - Omitted variables (GDP, democracy, religion, etc.)
   - Measurement error in surveys
   - Policy vs practice (de jure vs de facto)

8. **Implications**
   - If policies predict well: Suggests policy environment shapes attitudes
   - If policies predict poorly: Suggests attitudes evolve independently
   - Specific policies to focus on: Where should reform efforts go?

---

## Code Organization

### Recommended Notebook Structure

```
technical-details/supervised-learning/main.ipynb

Section 1: Setup and Data Preparation
- Import libraries
- Load policy and attitudes data
- Merge datasets
- Extract attitude PC scores
- Create binary/multiclass targets
- Define feature set

Section 2: Task A1a - PC1 Regression
- Train models (Linear, Ridge, Lasso, RF)
- Compare performance
- Feature importance
- Visualizations

Section 3: Task A1b - PC1 Binary Classification
- Train models
- Confusion matrix
- ROC curve
- Feature importance (odds ratios)

Section 4: Task A1c - PC1 Multiclass Classification
- Train models
- 3x3 confusion matrix
- Per-class metrics
- Analysis of "Moderate" class

Section 5: Task A2 - PC2 Regression (Exploratory)
- Ridge regression
- Feature importance
- Compare to PC1

Section 6: Task A3 - PC3 Regression (Exploratory)
- Ridge regression
- Feature importance
- Summary across all PCs

Section 7: Task B - Individual Attitudes (11 Regressions)
- Loop through all attitudes
- Create summary table
- R² comparison visualization
- Detailed analysis of top 3

Section 8: Overall Comparison
- Master summary table
- Top policy predictors across tasks
- Performance visualization

Section 9: Outlier Analysis
- Identify hard-to-predict countries
- Investigate characteristics
- Hypothesize why outliers exist

Section 10: Discussion and Conclusions
- Answer key questions
- Limitations
- Implications
- Future directions
```

---

## Success Criteria

By the end, you should be able to answer:

1. **Can policies predict attitudes?**
   - Yes/No + quantify with R² and accuracy
   
2. **How well?**
   - PC1: % of variance explained
   - Binary: % accuracy
   - Compare to baseline (random)

3. **Which policies matter most?**
   - Top 3-5 consistent predictors
   - Type: maternity/paternity, financial/temporal, universal/selective

4. **Which attitudes are most predictable?**
   - Ranking of 11 attitudes by R²
   - Economic vs political vs domestic

5. **What are the outliers?**
   - Countries that don't fit
   - Why they might be exceptions

6. **What does it mean?**
   - Policy-attitude relationship strength
   - Implications for policy reform
   - Suggestions for future research

---

## Next Steps

1. ✅ Review this workflow plan
2. ⬜ Create `main.ipynb` with section structure
3. ⬜ Implement Part 1: Data Preparation
   - Merge datasets
   - Extract PC scores
   - Create all targets
4. ⬜ Implement Task A1a: PC1 Regression (full workflow)
   - This establishes your code patterns
5. ⬜ Replicate for A1b, A1c (similar code, different targets)
6. ⬜ Implement A2, A3 (exploratory PC2, PC3)
7. ⬜ Implement Task B (11 individual attitudes)
   - Use loop to automate
8. ⬜ Create comparison visualizations
9. ⬜ Write interpretation and discussion
10. ⬜ Review and refine

Good luck! This comprehensive analysis will provide deep insights into how family policies relate to gender attitudes across countries.
