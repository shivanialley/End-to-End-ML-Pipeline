# Titanic Survival Prediction - End-to-End Machine Learning Pipeline

## Overview
This repository contains an end-to-end machine learning pipeline built to predict passenger survival on the Titanic. Rather than treating machine learning models as black boxes, this project emphasizes a structured, transparent, and reproducible workflow. It covers the full lifecycle of a predictive modeling task: exploratory data analysis, rigorous data cleaning, feature engineering, model training, and performance evaluation.


## Pipeline Architecture

1. **Data Loading & Inspection**: 
   * Imported the raw dataset using `pandas` to examine its structural layout, data types, and initial missing value distributions.
2. **Data Cleaning & Preprocessing**: 
   * Dropped high-cardinality and unstructured text attributes (`PassengerId`, `Name`, `Ticket`, and `Cabin`) that carry no direct numerical predictive value for a baseline model.
   * Addressed missing values in the `Age` feature using median imputation to preserve sample size and mitigate distribution bias.
3. **Feature Encoding**: 
   * Applied one-hot encoding (`pd.get_dummies`) to transform categorical text features (`Sex`, `Embarked`) into numerical representations suitable for machine learning algorithms.
4. **Data Splitting**: 
   * Partitioned the dataset into an **80-20 train-test split** using `train_test_split` with a fixed random state to ensure reproducibility and prevent data leakage during evaluation.
5. **Model Training & Evaluation**: 
   * Trained a **Random Forest Classifier** (`n_estimators=100`) to capture complex, non-linear relationships.
   * Evaluated generalization performance on unseen test data using core classification metrics: Accuracy, Precision, Recall, and F1-Score.



## Key Learnings & Engineering Challenges

Developing this pipeline provided valuable insights into real-world data preprocessing considerations:

* **Imputation Strategy Selection:** While dropping rows with missing age values is a quick fix, it introduces severe sample bias and discards valuable information. Implementing median imputation preserved the dataset's volume while maintaining robustness against extreme outliers.
* **Handling Unstructured Text Data:** Encountering a `ValueError` during initial model training due to raw text strings (e.g., passenger names) highlighted the critical importance of rigorous feature filtering prior to model ingestion.
* **Model Selection Rationale:** A Random Forest Classifier was chosen over baseline linear models (such as Logistic Regression) because survival outcomes depended heavily on complex, multi-variable interactions (e.g., the intersection of passenger class and gender), which tree-based ensembles model effectively.


## Model Performance Summary

Evaluated on the held-out test split, the Random Forest model achieved the following baseline metrics:

* **Accuracy**: ~82.12%
* **Precision**: ~79.41%
* **Recall**: ~75.00%
* **F1-Score**: ~77.14%


## Getting Started

To run this pipeline locally:
1. Ensure Python along with `pandas`, `numpy`, `scikit-learn`, and `matplotlib` are installed.
2. Place `titanic_dataset.csv` and `titanic_pipeline.ipynb` in the same local directory.
3. Open the notebook in Jupyter or VS Code and execute the cells sequentially.
