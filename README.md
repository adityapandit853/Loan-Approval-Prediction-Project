# Loan Approval Prediction System

A simple college-level Data Analytics and Machine Learning mini-project that explores loan applicant information and trains classification models to predict the `loan_status` field.

## Project objective

The project aims to:
- Understand and analyse loan applicant data.
- Clean and prepare the dataset for machine learning.
- Explore patterns in applicant and loan-related features using visualizations.
- Train and compare classification models.
- Evaluate predictions using suitable classification metrics.

> **Target-label note:** The dataset uses `0` and `1` in `loan_status`. Confirm the exact meaning of these labels (for example, approved or rejected) from the original dataset documentation before interpreting or presenting them. Until verified, this project refers to them as **Class 0** and **Class 1**.

## Dataset

**File:** `Loan_approval_data_2025.csv`

The supplied dataset contains:
- **50,000 records**
- **20 columns**
- **0 missing values** in the initial inspection
- **0 duplicate rows** in the initial inspection

The target distribution is:

| Target value | Records | Percentage |
|---|---:|---:|
| Class 0 | 22,477 | 44.95% |
| Class 1 | 27,523 | 55.05% |
| **Total** | **50,000** | **100%** |

### Dataset columns

| Column | Description |
|---|---|
| `customer_id` | Applicant/customer identifier; excluded from model features |
| `age` | Applicant age |
| `occupation_status` | Employment/occupation category |
| `years_employed` | Years of employment |
| `annual_income` | Annual income |
| `credit_score` | Credit score |
| `credit_history_years` | Length of credit history |
| `savings_assets` | Savings/assets value |
| `current_debt` | Current debt |
| `defaults_on_file` | Default indicator/count recorded in the file |
| `delinquencies_last_2yrs` | Delinquencies in the last two years |
| `derogatory_marks` | Derogatory marks |
| `product_type` | Loan product category |
| `loan_intent` | Stated loan purpose/intent |
| `loan_amount` | Requested loan amount |
| `interest_rate` | Interest rate |
| `debt_to_income_ratio` | Debt-to-income ratio |
| `loan_to_income_ratio` | Loan-to-income ratio |
| `payment_to_income_ratio` | Payment-to-income ratio |
| `loan_status` | Target variable to predict |

Column meanings should be checked against the dataset provider's documentation where needed.

## Machine learning models

The notebook trains and compares:

1. **Logistic Regression** – a baseline classification algorithm.
2. **Random Forest Classifier** – an ensemble of decision trees.

The notebook uses a preprocessing pipeline:
- Median imputation and standardization for numerical features.
- Most-frequent imputation and one-hot encoding for categorical features.
- `customer_id` is removed because it is an identifier rather than a meaningful applicant characteristic.
- An 80/20 stratified train-test split is used, with `random_state=42`.

The notebook reports:
- Accuracy
- Macro precision
- Macro recall
- Macro F1-score
- Classification report
- Confusion matrix

No accuracy result is claimed in advance. Run the notebook to obtain the actual test-set performance.

## Project workflow

1. Load the CSV dataset.
2. Inspect the dataset shape, data types, missing values and duplicates.
3. Analyse the target-class distribution.
4. Perform exploratory data analysis (EDA).
5. Visualize numerical feature distributions and credit score by target class.
6. Create a correlation heatmap.
7. Preprocess numerical and categorical features.
8. Train Logistic Regression and Random Forest models.
9. Compare model performance on the test set.
10. Use the selected model to predict the class for a sample applicant.

## Requirements

- Python 3.9 or later recommended
- Jupyter Notebook or JupyterLab

Install the required libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

## Project files

Keep these two files in the same directory:

```text
Loan-Approval-Prediction/
├── Loan_approval_data_2025.csv
├── Loan_Approval_Prediction_Mini_Project.ipynb
└── README.md
```

## How to run

1. Download or copy the dataset file `Loan_approval_data_2025.csv` into the project directory.
2. Place `Loan_Approval_Prediction_Mini_Project.ipynb` in the same directory.
3. Install the required Python libraries using the command above.
4. Start Jupyter Notebook:

   ```bash
   jupyter notebook
   ```

5. Open `Loan_Approval_Prediction_Mini_Project.ipynb`.
6. Run the notebook cells from top to bottom.
7. Review the EDA charts, model comparison table, classification report and confusion matrix.

The notebook loads the CSV using the relative filename `Loan_approval_data_2025.csv`. If the file is stored elsewhere, update the path in the data-loading cell.

## Understanding the evaluation metrics

- **Accuracy:** Overall proportion of correct predictions.
- **Precision:** Of the records predicted as a class, the proportion that truly belong to that class.
- **Recall:** Of the records that truly belong to a class, the proportion correctly identified.
- **F1-score:** Harmonic mean of precision and recall.
- **Confusion matrix:** Shows correct and incorrect predictions for each class.

Accuracy alone may not describe model quality, so compare precision, recall and F1-score as well.

## Limitations and responsible use

- The dataset's target-label meanings and feature definitions should be verified with the original source documentation.
- A model's performance on this dataset does not guarantee similar performance on real bank applications.
- Check for data leakage before interpreting results. In particular, confirm that all input features would be available at the time a real loan decision is made.
- The dataset's representativeness, collection method and possible synthetic-data characteristics are not established by this notebook.
- This is an educational project, not a real lending or credit-decision system. Do not use its predictions to approve or reject actual loan applicants.

## Future scope

- Test additional classification algorithms such as Decision Tree and Gradient Boosting.
- Perform cross-validation and hyperparameter tuning.
- Analyse feature importance and explain model predictions.
- Build a simple Streamlit interface for demonstration.
- Evaluate fairness and model performance across relevant applicant groups, where appropriate and lawful.


## Model results

The notebook was run using an 80/20 stratified train-test split. The test set contains **10,000 records**.

### Model comparison

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1-score |
|---|---:|---:|---:|---:|
| Random Forest | **91.23%** | 91.18% | 91.08% | 91.13% |
| Logistic Regression | 86.52% | 86.44% | 86.28% | 86.35% |

Random Forest performed better than Logistic Regression on all four reported metrics and was selected as the best model in this experiment.

### Random Forest classification report

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| 0 | 0.91 | 0.90 | 0.90 | 4,495 |
| 1 | 0.92 | 0.93 | 0.92 | 5,505 |
| **Macro average** | **0.91** | **0.91** | **0.91** | **10,000** |
| **Weighted average** | **0.91** | **0.91** | **0.91** | **10,000** |

### Random Forest confusion matrix

Rows are actual classes and columns are predicted classes.

|  | Predicted Class 0 | Predicted Class 1 |
|---|---:|---:|
| **Actual Class 0** | 4,029 | 466 |
| **Actual Class 1** | 411 | 5,094 |

The model correctly classified 9,123 of the 10,000 test records and incorrectly classified 877. This corresponds to an observed test error rate of **8.77%**.

> Class 0 and Class 1 are used here because the meaning of the target labels must be confirmed from the original dataset documentation before describing them as rejected or approved.

These results are from one train-test split. They are not a guarantee of performance on new or real-world bank applications. Further validation, data-leakage checks and testing on representative external data would be needed before making broader claims.
