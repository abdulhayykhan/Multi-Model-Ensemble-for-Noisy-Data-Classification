# Multi-Model Ensemble for Noisy Data Classification

A Machine Learning project for the **Complex Computing Problem (CCP)**. The project predicts whether a bank client will subscribe to a term deposit, using noisy real world data with missing values, outliers and irrelevant features. Three base models are compared with ensemble methods including Bagging, Random Forest, Boosting and soft voting.

## Student Information

- **Name:** Abdul Hayy Khan
- **Roll No:** 24F-AI-051
- **Course:** Machine Learning
- **Department:** Artificial Intelligence
- **University:** Dawood University of Engineering & Technology (DUET), Karachi

---

## Project Objective

The objective of this project is to handle noisy real world data through a complete machine learning pipeline and to compare individual models with ensemble learning techniques.

The project covers the following concepts:

- Data preprocessing
- Handling missing values
- Outlier treatment
- Feature scaling
- Feature selection
- Cross validation
- Classification models
- Ensemble learning
- Model comparison
- Evaluation metrics
- Confusion matrices
- Overfitting, pruning and regularization
- Data visualization

---

## Dataset

The project uses the **UCI Bank Marketing** dataset (`bank-additional-full.csv`).

- **Total Records:** 41,188 clients
- **Original Features:** 20 input columns
- **Target Variable:** `y`
- **Target Classes:**
  - `yes` → Client subscribed to a term deposit
  - `no` → Client did not subscribe

### Class Distribution

| Subscribed | Count |
|------------|------:|
| No | 36,548 |
| Yes | 4,640 |

Only 11.27% of the clients subscribed, so the dataset is imbalanced and accuracy alone is not a reliable measure for this problem.

---

## Data Preprocessing

The following preprocessing steps were performed in the notebook:

1. Checked the dataset structure, shape and target distribution.
2. Found the missing values, which are written as `unknown` in this dataset.
3. Removed the `duration` column because it is known only after the call ends and would leak the answer.
4. Converted `unknown` values into missing values and filled them using median and most frequent value imputation.
5. Fixed the `pdays` column, where 999 means the client was never contacted before.
6. Clipped outliers in numeric columns using the IQR method.
7. Applied standard scaling on numeric features.
8. Applied one-hot encoding on categorical features.
9. Selected the top 30 features out of 57 encoded features using SelectKBest.
10. Split the dataset into 80% training data and 20% testing data with stratification.

All preprocessing steps are part of a pipeline, so during cross validation they are fitted only on the training folds.

---

## Machine Learning Models

### Base Models

- **Decision Tree** with pruning (`max_depth=6`, `min_samples_leaf=20`) and balanced class weights
- **Gaussian Naive Bayes**
- **Linear SVM** (`C=0.1`) with balanced class weights

### Ensemble Models

- **Bagging** with 100 decision trees
- **Random Forest** with 200 trees
- **Boosting** using AdaBoost with 200 shallow trees
- **Soft Voting** combining the Decision Tree, Naive Bayes and SVM models

Every model was evaluated with 5-fold cross validation on the training data and then tested on the held-out test set.

---

## Model Evaluation

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC AUC
- Confusion Matrix
- Classification Report

### Model Comparison

| Model | CV F1 | Accuracy | Precision | Recall | F1 Score | ROC AUC |
|-------|------:|---------:|----------:|-------:|---------:|--------:|
| Decision Tree | 0.478 | 0.831 | 0.363 | 0.658 | 0.468 | 0.799 |
| Naive Bayes | 0.428 | 0.862 | 0.405 | 0.486 | 0.442 | 0.779 |
| SVM (linear) | 0.441 | 0.829 | 0.356 | 0.644 | 0.459 | 0.798 |
| Bagging (Decision Trees) | 0.465 | 0.873 | 0.449 | 0.569 | 0.502 | 0.794 |
| Random Forest | 0.486 | 0.867 | 0.435 | 0.621 | 0.512 | 0.803 |
| Boosting (AdaBoost) | 0.334 | 0.901 | 0.666 | 0.242 | 0.355 | 0.810 |
| Voting (DT + NB + SVM) | 0.450 | 0.875 | 0.449 | 0.484 | 0.466 | 0.799 |

> Random Forest achieved the highest F1 score on the test set, with Bagging close behind it.

---

## Best Performing Model

Based on the **F1 Score**, Random Forest performed the best.

**Random Forest F1 Score: 0.512**

Boosting achieved the highest accuracy and ROC AUC, but its recall was low, which means it missed most of the actual subscribers. This shows why accuracy alone can be misleading on imbalanced data.

---

## Overfitting, Pruning and Regularization

An unpruned decision tree memorized the training data and performed much worse in cross validation. Pruning the tree reduced this gap and improved the validation F1 score. The same control was studied in the SVM through the `C` parameter, where very small values underfit the data and larger values stopped improving the validation score.

---

## Visualizations

The notebook contains the following visualizations:

- Target distribution
- Missing values in categorical columns
- Outlier boxplots
- Correlation heatmap
- Top 15 important features
- F1 score comparison
- Model comparison chart
- ROC curves
- Confusion matrices for all models
- Effect of pruning on the decision tree

---

## Technologies Used

- **Python**
- **Pandas**
- **NumPy**
- **Matplotlib**
- **Seaborn**
- **Scikit-learn**
- **Jupyter Notebook**

---

## Project Structure

```text
ML_CCP_Multi_Model_Ensemble/
│
├── ML_CCP_Notebook.ipynb
├── ML_CCP_Report.pdf
├── README.md
├── requirements.txt
├── results_summary.csv
├── summary.json
├── data/
│   └── bank-additional-full.csv
└── figures/
```

---

## Conclusion

Random Forest gave the best balance of precision and recall for finding likely subscribers, and Bagging was a close second. Boosting looked good on accuracy but missed too many subscribers, while the voting model was stable but not the best. The project shows that with noisy and imbalanced data, proper preprocessing and ensemble methods give a more reliable result than any single model.

**Load → Explore → Clean → Encode → Split → Scale → Train → Ensemble → Evaluate → Compare → Visualize**

---

## Dataset Reference

Moro, S., Cortez, P. and Rita, P. (2014). *A data-driven approach to predict the success of bank telemarketing.* Decision Support Systems, 62, pp. 22-31. Dataset from the UCI Machine Learning Repository (Bank Marketing).
