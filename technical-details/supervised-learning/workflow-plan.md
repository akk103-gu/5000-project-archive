# Supervised Learning Workflow Plan

## Overview
This document outlines the workflow for implementing supervised learning models to explore how family leave policies predict attitudes toward women across countries.

## Research Question

**Can family leave policies predict attitudes toward women?**

Specifically: Do countries with more generous family leave policies tend to have more progressive attitudes toward women's social position?

## Data Sources

### Input Data Files
1. **Policy Data**: `data/processed-data/oecd-family-database/[policy-file].csv`
   - ~15 policy variables including:
     - Continuous: `mtlv_min_amt`, `mtlv_pdr`, `mtlv_pre_max_dur`, `mtlv_tencont_months`, `paid_paternity`
     - Binary: `mtlv_ten_any`, `gvt_subsidized`, `dismissal_prohibited`, etc.
   - Will be used as **FEATURES (predictors)**
   
2. **Attitudes Data**: `data/processed-data/attitudes/world-values-survey/wvs_clean.csv`
   - 66 countries
   - 11 attitude variables
   - Already cleaned and processed
   - Will be used as **TARGETS (what we predict)**

3. **Dimensionality Reduction Results** (already computed):
   - Policy PCA: PC1 (20.0% variance), PC2 (14.8%), PC3 (14.0%), PC4 (12.9%)
   - Attitudes PCA: PC1 (42.8% variance), PC2 (16.3%), PC3 (13.2%)

---

## Workflow Structure

### Part 1: Data Preparation

#### Step 1.1: Load and Merge Datasets

#### Step 1.2: Load Pre-computed PCA Scores
```python
# Option A: Re-run PCA from dimensionality reduction notebooks
# - Copy PCA code from dim-red-policy.ipynb (for FEATURES)
# - Copy PCA code from dim-red-attitudes.ipynb (for TARGETS)
# - Extract PC scores for merged countries only

# Option B: Save PCA scores during dimensionality reduction phase
# - Go back to dim-red notebooks
# - Add code to save PC scores as CSV
# - Load those saved scores here

# Result: 
# - policy_pc1, policy_pc2, policy_pc3, policy_pc4 for each country (FEATURES)
# - attitude_pc1, attitude_pc2, attitude_pc3 for each country (TARGETS)
```

#### Step 1.3: Create Target Variables

```python
# REGRESSION TARGET: Attitude PC1 Score (Continuous)
# - Use attitude PC1 as-is from PCA
# - Represents general progressive/conservative dimension (42.8% variance)
# - Higher values = more progressive attitudes

# BINARY TARGET: Progressive/Conservative Classification
# - Calculate median of attitude PC1
# - Create binary: 1 if above median (progressive), 0 if below (conservative)
# - Check class balance (should be ~50/50)
# - Store as: attitude_binary

# MULTICLASS TARGET: Attitude Tiers
# - Use pd.qcut to split attitude PC1 into tertiles
# - Labels: 'Conservative' (0), 'Moderate' (1), 'Progressive' (2)
# - Check class balance (should be ~33/33/33)
# - Store as: attitude_multiclass

# Display summary statistics for each target
```

#### Step 1.4: Define Feature Sets
```python
# FEATURE SET 1: Raw Policy Variables (~15 variables)
# - All policy variables from merged dataset
# - Includes both continuous and binary policy indicators
# - Example columns: mtlv_pre_max_dur, mtlv_pdr, paid_paternity, gvt_subsidized, etc.
# - Will need to standardize before modeling

# FEATURE SET 2: Policy PC Scores (4-7 components)
# - PC1, PC2, PC3, PC4 from policy PCA (captures ~62% of variance)
# - Already standardized (mean=0, std=1)
# - Reduces dimensionality and handles multicollinearity
# - May lose some predictive information

# Recommendation: Try BOTH feature sets and compare performance
# - Raw variables: More interpretable ("maternity leave duration predicts attitudes")
# - PC scores: Better for small samples, handles correlation

# Create both versions:
# X_raw = merged[policy_columns]
# X_pca = merged[['policy_pc1', 'policy_pc2', 'policy_pc3', 'policy_pc4']]
```

---

### Part 2: Train-Test Split Strategy

```python
# Challenge: Small sample size (~40-50 countries)
# Cannot do traditional 80/20 split - too few test samples

# Strategy 1: K-Fold Cross-Validation
# - Use 5-fold or 10-fold CV
# - Each country appears in test set exactly once
# - Report average performance across folds
# - Recommendation: Use this for model evaluation

# Strategy 2: Leave-One-Out Cross-Validation (LOOCV)
# - Train on n-1 countries, test on 1
# - Repeat for all countries
# - Very thorough but computationally expensive
# - Use if you have time

# Strategy 3: Stratified K-Fold (for classification)
# - Ensures each fold has similar class distribution
# - Important for binary/multiclass targets

# DO NOT use simple train_test_split - sample size too small
```

---

### Part 3: Model Selection

#### For Each Task Type:

##### Regression Models (Continuous Targets)
```python
# Model 1: Linear Regression (Baseline)
# - Simple, interpretable
# - Check R² and RMSE
# - Examine coefficients to see which features matter most

# Model 2: Ridge Regression
# - Regularized linear model
# - Helps with multicollinearity (important if using raw variables)
# - Tune alpha parameter with cross-validation

# Model 3: Lasso Regression
# - Regularized with feature selection
# - Can identify most important predictors
# - Some coefficients will be exactly 0

# Model 4: Random Forest Regressor
# - Non-linear relationships
# - Feature importance scores
# - Less interpretable but often better performance

# Model 5: Gradient Boosting Regressor (Optional)
# - Often best performance
# - Risk of overfitting with small samples

# Recommendation: Start with Linear + Ridge, add Random Forest
```

##### Binary Classification Models
```python
# Model 1: Logistic Regression (Baseline)
# - Interpretable coefficients (odds ratios)
# - Check accuracy, precision, recall, F1-score
# - Examine coefficients

# Model 2: Ridge/Lasso Logistic Regression
# - Regularized versions
# - Better with correlated features

# Model 3: Random Forest Classifier
# - Non-linear decision boundaries
# - Feature importance
# - Good for small samples

# Model 4: Support Vector Machine (SVM) (Optional)
# - Can work well with small samples
# - Tune C and kernel parameters

# Recommendation: Logistic Regression + Random Forest
```

##### Multiclass Classification Models
```python
# Same models as binary, but with multiclass setting
# - Logistic Regression with multi_class='multinomial'
# - Random Forest (naturally handles multiclass)
# - SVM with multiclass strategy

# Additional metrics:
# - Confusion matrix to see which classes are confused
# - Per-class precision/recall
```

---

### Part 4: Implementation Workflow

#### Task 1: Policies → Attitudes (Regression)

```python
# GOAL: Predict attitude PC1 (continuous progressive/conservative score) from policy variables

# 1. Prepare data
# X = policy variables (raw or PC scores)
# y = attitude_pc1 (continuous target)

# 2. Standardize features if using raw policy variables
# scaler = StandardScaler()
# Note: Only fit scaler on training data within CV loop to prevent data leakage
# If using policy PC scores, already standardized

# 3. Set up cross-validation
# cv = KFold(n_splits=5, shuffle=True, random_state=42)
# Note: 5-fold means ~8-10 countries in each test fold

# 4. Train baseline model: Linear Regression
# model = LinearRegression()
# scores = cross_val_score(model, X, y, cv=cv, scoring='r2')
# Report: mean R², std R², mean RMSE
# Interpretation: What % of attitude variance can policies explain?

# 5. Train regularized models
# Ridge Regression:
#   - Tune alpha in [0.01, 0.1, 1, 10, 100, 1000]
#   - Use GridSearchCV with inner CV
#   - Helps with multicollinearity among policy variables
# Lasso Regression:
#   - Tune alpha in [0.001, 0.01, 0.1, 1, 10]
#   - Performs feature selection (some coefficients → 0)
#   - Identifies which policies matter most

# 6. Train Random Forest Regressor
# rf = RandomForestRegressor(random_state=42)
# Tune parameters:
#   - n_estimators: [50, 100, 200]
#   - max_depth: [3, 5, 7, None]
#   - min_samples_split: [2, 5, 10]
# Watch for overfitting: train R² >> test R²
# With ~40 samples, simpler trees may work better

# 7. Compare all models
# Create summary table:
# | Model | Mean R² | Std R² | Mean RMSE | Best Params |
# Choose best model based on:
#   - Highest mean R²
#   - Low std (stable across folds)
#   - Not overfitting (check train vs test)

# 8. Feature importance analysis (for best model)
# If Linear/Ridge/Lasso:
#   - Extract coefficients
#   - Sort by absolute value
#   - Plot top 10 features
#   - Interpretation: Which policies most strongly predict attitudes?
# If Random Forest:
#   - Extract feature_importances_
#   - Plot top 10
#   - Interpretation: Which policies contribute most to predictions?

# 9. Visualize predictions
# Scatter plot: predicted attitude PC1 vs actual attitude PC1
# - Add diagonal line (perfect predictions)
# - Label countries as points
# - Color by predicted tertile (Conservative/Moderate/Progressive)
# Identify outliers:
#   - Countries with much higher attitudes than policies predict
#   - Countries with much lower attitudes than policies predict

# 10. Residual analysis
# Plot residuals (actual - predicted) vs predicted values
# Check for patterns:
#   - Random scatter = good
#   - Systematic pattern = model missing something
```

#### Task 2: Policies → Attitudes (Binary Classification)

```python
# GOAL: Classify countries as Progressive (1) or Conservative (0) based on policies

# 1. Prepare data
# X = policy variables
# y = attitude_binary (0 = conservative, 1 = progressive)

# 2. Check class balance
# print(y.value_counts())
# Should be roughly 50/50 from median split

# 3. Set up stratified cross-validation
# cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
# Ensures each fold has balanced classes

# 4. Train baseline: Logistic Regression
# model = LogisticRegression(max_iter=1000, random_state=42)
# Evaluate multiple metrics:
#   - Accuracy: Overall correct predictions
#   - Precision: Of predicted progressive, how many actually are?
#   - Recall: Of actual progressive, how many did we catch?
#   - F1-score: Harmonic mean of precision and recall
#   - ROC-AUC: Area under ROC curve (discrimination ability)
# Use cross_val_score for each metric

# 5. Train regularized logistic regression
# Ridge (L2) penalty:
#   - LogisticRegression(penalty='l2', C=X)
#   - Tune C (inverse of regularization): [0.01, 0.1, 1, 10, 100]
#   - Smaller C = more regularization
# Lasso (L1) penalty:
#   - LogisticRegression(penalty='l1', solver='liblinear', C=X)
#   - Can perform feature selection
#   - Use same C values

# 6. Train Random Forest Classifier
# rf = RandomForestClassifier(random_state=42)
# Tune same parameters as regression version
# Check class probabilities for decision boundary analysis

# 7. Compare models
# Table: | Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
# Select best model

# 8. Confusion matrix (for best model)
# Use cross_val_predict to get predictions for all samples
# predictions = cross_val_predict(best_model, X, y, cv=cv)
# confusion_matrix(y, predictions)
# Visualize as heatmap:
#   - True Negatives (Conservative → Conservative): Correct
#   - True Positives (Progressive → Progressive): Correct
#   - False Positives (Conservative → Progressive): Type I error
#   - False Negatives (Progressive → Conservative): Type II error
# Question: Which error is more common?

# 9. Feature importance
# For logistic regression:
#   - Coefficients represent log-odds
#   - Positive = increases probability of progressive
#   - Negative = increases probability of conservative
#   - Convert to odds ratios: exp(coefficient)
# For Random Forest:
#   - Feature importances (0-1 scale)

# 10. Probability analysis
# Get predicted probabilities for all countries
# proba = best_model.predict_proba(X)[:, 1]  # Probability of progressive
# Create dataframe: country, actual class, predicted class, probability
# Identify:
#   - High confidence correct (prob near 0 or 1, correct prediction)
#   - Low confidence (prob near 0.5) - these countries are "borderline"
#   - High confidence wrong (strong prediction but incorrect)

# 11. ROC Curve visualization
# Plot ROC curve for best model
# Shows trade-off between true positive rate and false positive rate
# AUC close to 1.0 = excellent, 0.5 = random guessing
```

#### Task 3: Policies → Attitudes (Multiclass Classification)

```python
# GOAL: Classify countries into Conservative/Moderate/Progressive based on policies

# 1. Prepare data
# X = policy variables
# y = attitude_multiclass (0=Conservative, 1=Moderate, 2=Progressive)

# 2. Check class balance
# print(y.value_counts())
# Should be roughly 33/33/33 from tertile split

# 3. Set up stratified CV
# cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# 4. Train Logistic Regression (multinomial)
# model = LogisticRegression(multi_class='multinomial', max_iter=1000)
# Metrics:
#   - Overall accuracy
#   - Macro-averaged F1 (average of F1 for each class)
#   - Weighted F1 (weighted by class size)
# Use cross_val_score with scoring='accuracy' and scoring='f1_macro'

# 5. Train regularized versions
# Ridge: penalty='l2', tune C
# Lasso: penalty='l1', tune C (if solver supports it)

# 6. Train Random Forest Classifier
# Same as binary version
# Naturally handles multiclass

# 7. Compare models
# Table: | Model | Accuracy | Macro F1 | Weighted F1 |

# 8. Confusion matrix (3x3)
# Rows = actual class, Columns = predicted class
# Heatmap with all 9 cells
# Questions:
#   - Are Conservative and Progressive easily distinguished?
#   - Is Moderate often confused with Conservative or Progressive?
#   - Which class is hardest to predict?

# 9. Per-class metrics
# Classification report:
# precision    recall  f1-score   support
# Conservative    X        X        X         N
# Moderate        X        X        X         N
# Progressive     X        X        X         N
# Identifies which classes are well-predicted vs poorly-predicted

# 10. Feature importance
# Same as binary task

# 11. Probability analysis (for each class)
# predict_proba gives [P(Conservative), P(Moderate), P(Progressive)]
# For each country:
#   - What's the predicted class?
#   - What's the confidence (max probability)?
#   - Is there a close second choice?
# Identify countries where model is uncertain (probabilities similar)
```

---

### Part 5: Model Evaluation and Comparison

#### Across All Three Tasks:
```python
# Create master comparison table showing best model for each task

# Example table:
# | Task Type | Best Model | Performance | Key Insight |
# | Regression | Ridge (α=1.0) | R²=0.45 | Policies explain 45% of attitude variance |
# | Binary | Random Forest | Accuracy=0.78 | Can classify progressive/conservative with 78% accuracy |
# | Multiclass | Logistic Reg | Accuracy=0.62 | Moderate class often misclassified |

# Questions to answer:
# 1. How well can policies predict attitudes overall?
#    - Look at R² for regression
#    - Look at accuracy for classification
#    - Compare to baseline (random guessing)

# 2. Which task type works best?
#    - Regression: Captures nuance but may have low R²
#    - Binary: Simpler, may have higher accuracy
#    - Multiclass: Most granular, but "Moderate" may be hard to predict

# 3. Which features matter most consistently?
#    - Compare feature importance across all 3 tasks
#    - Do the same policies show up as important?
#    - Create summary: "Top 5 policies that predict attitudes"

# 4. Are there systematic patterns in errors?
#    - Which countries are consistently mispredicted?
#    - Do outliers appear across multiple tasks?
#    - What might explain these outliers?
```

---

### Part 6: Visualization and Interpretation

#### Regression Task Visualizations:
```python
# 1. Predicted vs Actual scatter plot
# - X-axis: Actual attitude PC1
# - Y-axis: Predicted attitude PC1
# - Add diagonal line (perfect predictions)
# - Label countries as points (or hover labels)
# - Color by region or actual tertile
# - Add R² value in corner
# Interpretation: How close are points to diagonal? Where are outliers?

# 2. Residual plot
# - X-axis: Predicted attitude PC1
# - Y-axis: Residuals (actual - predicted)
# - Add horizontal line at y=0
# - Look for patterns:
#   - Random scatter = good model
#   - Funnel shape = heteroscedasticity
#   - Curve = non-linear relationship missed
# Identify largest positive and negative residuals (biggest errors)

# 3. Feature importance bar chart
# - Top 10 most important policy features
# - For linear models: coefficient magnitude
# - For tree models: feature importance scores
# - Add labels showing direction (positive/negative effect)
# Interpretation: Which policies most strongly predict progressive attitudes?

# 4. Coefficient plot (if using linear model)
# - All features with confidence intervals
# - Horizontal line at 0
# - Features with CI crossing 0 = not significant
# - Helps identify which policies reliably predict attitudes
```

#### Binary Classification Visualizations:
```python
# 1. Confusion matrix heatmap
# - 2x2 grid: Actual (rows) vs Predicted (columns)
# - Annotate with counts and percentages
# - Color scale showing frequency
# - Labels: Conservative/Progressive
# Questions:
#   - How many correct vs incorrect?
#   - Which error is more common (FP or FN)?

# 2. ROC Curve
# - X-axis: False Positive Rate
# - Y-axis: True Positive Rate
# - Show AUC score in legend
# - Add diagonal line (random classifier)
# - If comparing models: overlay multiple curves
# Interpretation: How well can model discriminate?

# 3. Probability distribution
# - Histogram of predicted probabilities
# - Separate distributions for actual Conservative vs Progressive
# - Shows how confident predictions are
# - Good model: two distinct peaks near 0 and 1
# - Poor model: overlapping distributions

# 4. Feature importance
# - Same as regression
# - For logistic regression: can show odds ratios
#   - OR > 1: increases odds of progressive
#   - OR < 1: decreases odds of progressive
```

#### Multiclass Classification Visualizations:
```python
# 1. Confusion matrix heatmap (3x3)
# - Rows: Conservative, Moderate, Progressive (actual)
# - Columns: Conservative, Moderate, Progressive (predicted)
# - Normalize by row to show percentages
# - Diagonal = correct predictions
# Questions:
#   - Is Moderate class confused with Conservative or Progressive?
#   - Are Conservative and Progressive well-separated?

# 2. Per-class performance bar chart
# - X-axis: Conservative, Moderate, Progressive
# - Y-axis: F1-score (or precision/recall)
# - Shows which classes are well-predicted
# - Typically: Moderate has lowest F1

# 3. Feature importance
# - Same bar chart as before
# - Note: Features may affect classes differently
```

#### Overall Summary Visualizations:
```python
# 1. Model performance comparison
# - Bar chart with 3 groups (Regression, Binary, Multiclass)
# - Y-axis: Performance metric (R², Accuracy)
# - Different colored bars for different models
# - Error bars showing CV standard deviation
# Shows: Which model type works best? Which algorithm?

# 2. Top policy predictors summary
# - Combined feature importance across all 3 tasks
# - Rank policies by how often they appear in top 5
# - Create "consensus" ranking of most important policies

# 3. Country-level analysis table
# - For each country:
#   - Actual attitude category
#   - Predicted attitude (from each task)
#   - Prediction errors
# - Sort by total error to identify hardest countries to predict
# - Flag outliers for discussion
```

---

### Part 7: Interpretation and Discussion

#### Things to Discuss:

##### Overall Predictive Power:
```
# How well can policies predict attitudes?
# - Regression R²: What % of attitude variance do policies explain?
#   - R² < 0.3: Weak relationship, other factors matter more
#   - R² 0.3-0.5: Moderate relationship
#   - R² > 0.5: Strong relationship (rare in social science)
# - Classification accuracy: Better than random (50% for binary, 33% for multiclass)?
# - Are predictions stable across CV folds? (Low std = yes)

# Interpretation example:
# "Policies explain 35% of cross-country variation in attitudes (R²=0.35),
# suggesting that while policy generosity is associated with progressive attitudes,
# other factors like history, religion, and economic development also play important roles."
```

##### Which Policies Matter Most?
```
# From feature importance analysis:
# - Which 3-5 policies consistently appear as top predictors?
# - Do maternity leave policies predict better than paternity leave?
# - Do tenure-based vs universal policies matter?
# - Are financial policies (payment rates) or time-based (duration) more important?

# Example insights:
# "Paid paternity leave is the strongest predictor of progressive attitudes (coef=0.42),
# suggesting that gender-equal family policies may be linked to broader gender equality norms."

# "Interestingly, maternity leave duration does not significantly predict attitudes,
# while payment rate does, suggesting quality matters more than quantity."
```

##### Task-Specific Findings:

###### Regression Task:
```
# - Continuous attitudes allow nuanced predictions
# - May reveal non-linear relationships
# - Outliers are informative: which countries don't fit the pattern?
```

###### Binary Classification:
```
# - Can we reliably distinguish progressive from conservative countries based on policies?
# - What's the accuracy? Is it actionable (>70%)?
# - Confusion matrix: Do we make more false positives or false negatives?
#   - FP: Predict progressive but actually conservative
#   - FN: Predict conservative but actually progressive
# - Countries near decision boundary (prob ~0.5) are genuinely "moderate"
```

###### Multiclass Classification:
```
# - Is "Moderate" a distinct category or just "in between"?
# - Confusion matrix likely shows Moderate confused with both extremes
# - Per-class F1 scores: Conservative and Progressive likely higher than Moderate
# - This suggests attitudes exist on a continuum, not discrete categories
```

##### Outlier Countries:
```
# Countries with large prediction errors warrant discussion:

# High Residual (More progressive attitudes than policies predict):
# - May have recent progressive social movements
# - May have barriers to policy implementation (political gridlock?)
# - May have progressive attitudes without institutional support
# Example: "Country X has progressive attitudes (PC1=0.8) but minimal policies (PC1=-0.3),
# suggesting grassroots support for reform that hasn't yet translated into law."

# Low Residual (More conservative attitudes than policies predict):
# - May have top-down policy reforms ahead of cultural change
# - May have legacy policies from different political era
# - Economic incentives (e.g., labor shortage) drove policy, not attitudes
# Example: "Country Y has generous policies but conservative attitudes,
# possibly reflecting pronatalist economic policies rather than gender equality values."
```

##### Feature Set Comparison:
```
# Raw policy variables vs PC scores:
# - Which feature set had better performance?
# - If PC scores won: Suggests policy generosity is what matters, not specific policies
# - If raw variables won: Suggests specific policy details matter beyond general generosity
# - This tells you whether attitudes respond to overall policy environment or specific provisions
```

##### Limitations to Address:
```
# 1. Small sample size (~40-50 countries)
#    - Limits statistical power
#    - Can't use complex models
#    - Results may not generalize to countries without data

# 2. Cross-sectional data
#    - Can't establish causality (do policies shape attitudes or vice versa?)
#    - Can only show correlation
#    - Would need longitudinal data to see if policy changes → attitude changes

# 3. Measurement issues
#    - Attitude data from surveys: response bias, translation issues
#    - Policy data may not capture implementation (de jure vs de facto)
#    - Timing: Policies and attitudes measured in different years?

# 4. Omitted variables
#    - Economic development (GDP per capita)
#    - Political system (democracy vs autocracy)
#    - Religion and cultural traditions
#    - Colonial history
#    - These confounders may explain both policies AND attitudes

# 5. Selection bias
#    - Countries with both datasets may not be representative
#    - May oversample certain regions or development levels
#    - Check: What's the geographic/economic distribution of your sample?

# 6. Ecological fallacy
#    - Country-level attitudes may not reflect individual-level dynamics
#    - Relationship between policies and attitudes may differ within vs between countries
```

##### Implications and Contributions:
```
# What does this analysis contribute to understanding family policy and gender attitudes?

# If policies predict attitudes well:
# - Suggests policy environments may shape cultural norms
# - Policymakers: Generous family policies may contribute to gender equality beyond just material benefits
# - Specific policies that matter most: Focus reform efforts there

# If policies predict attitudes poorly:
# - Suggests attitudes and policies evolve somewhat independently
# - Other factors (religion, history, economic development) may be more important
# - Policy reform alone may not change attitudes

# Specific contributions:
# - Identifies which specific policies are linked to progressive attitudes
# - Reveals countries that defy the general pattern (outliers)
# - Provides baseline for future research with more data or longitudinal design
```

---

## Code Organization

### Recommended File Structure:
```
technical-details/supervised-learning/
├── workflow-plan.md (this document)
├── main.ipynb (main analysis notebook)
└── results/
    ├── model-performance.csv
    ├── feature-importance.csv
    └── predictions.csv
```

### Notebook Structure for main.ipynb:
```
Section 1: Introduction and Setup
- Import libraries
- Load data
- Merge datasets
- Overview of research question

Section 2: Data Preparation
- Load/compute PCA scores
- Create target variables (continuous, binary, multiclass)
- Define feature sets (raw vs PC scores)
- Train-test strategy (cross-validation setup)

Section 3: Task 1 - Regression (Policies → Attitude PC1)
- Baseline model
- Regularized models  
- Random Forest
- Model comparison
- Feature importance
- Visualizations

Section 4: Task 2 - Binary Classification (Policies → Progressive/Conservative)
- Logistic regression
- Regularized versions
- Random Forest
- Model comparison
- Confusion matrix
- ROC curve
- Feature importance

Section 5: Task 3 - Multiclass Classification (Policies → Attitude Tiers)
- Multinomial logistic regression
- Random Forest
- Model comparison
- Confusion matrix (3x3)
- Per-class metrics
- Feature importance

Section 6: Overall Comparison and Interpretation
- Compare all three tasks
- Identify top policy predictors
- Outlier analysis
- Discussion of findings
- Limitations

Section 7: Conclusions
- Summary of key findings
- Implications
- Future directions
```

---

## Key Implementation Notes

### Handling Small Sample Size:
- Use cross-validation, NOT train-test split
- Be cautious of overfitting (prefer simpler models)
- Report both mean AND std of CV scores
- Consider using fewer features (PC scores instead of raw variables)

### Dealing with Multicollinearity:
- Attitude variables likely correlated (that's why PC1 is 42%!)
- Policy variables also likely correlated
- Use Ridge/Lasso regularization OR use PC scores as features

### Standardization:
- Already done for PCA
- If using raw variables, standardize again before modeling
- Use StandardScaler, fit on training folds only (prevent data leakage)

### Random States:
- Set random_state=42 (or any number) for reproducibility
- Use same random state for all models to ensure fair comparison

### Model Complexity:
- Start simple (linear models)
- Add complexity only if it improves CV performance
- Watch for overfitting (train score >> test score)

---

## Success Criteria

By the end of this analysis, you should be able to answer:

1. **Can policies predict attitudes?** 
   - Quantify with R² (regression) and accuracy (classification)
   - Compare to baseline (random guessing)

2. **How well?**
   - Regression: What % of attitude variance do policies explain?
   - Binary: Can we classify progressive vs conservative with >70% accuracy?
   - Multiclass: Can we distinguish all three tiers, or just extremes?

3. **Which policies matter most?**
   - Top 3-5 policy predictors from feature importance analysis
   - Do maternity, paternity, or universal policies predict best?
   - Financial vs time-based policies?

4. **Are there outliers?** 
   - Countries where policies don't predict attitudes well
   - Why might they be exceptions? (Recent reforms? Cultural factors?)

5. **What are the implications?**
   - Do policies shape attitudes, or is the relationship weak?
   - Where should policymakers focus reform efforts?
   - What does this tell us about the policy-culture relationship?

6. **What are the limitations?**
   - Acknowledge sample size, cross-sectional design, omitted variables
   - Suggest future research directions

---

## Next Steps

1. Review this workflow plan
2. Set up main.ipynb notebook with section headers
3. Start with **Part 1: Data Preparation**
   - Load and merge datasets
   - Check sample size after merge
   - Create all target variables
4. Implement **Task 1 (Regression)** completely
   - This will establish your code patterns
   - Debug any issues with small sample
5. Replicate for **Tasks 2 and 3** (Binary and Multiclass)
   - Most code will be similar
   - Just change target variable and metrics
6. Create **comparison visualizations**
7. Write **interpretation and discussion**

Good luck! This analysis will provide valuable insights into how family policies relate to gender attitudes across countries.
