# Understanding the Machine Learning Workflow

## Introduction

Machine Learning is a process where systems learn patterns from data and make predictions without being explicitly programmed for every task. A successful ML system follows a structured workflow from raw data collection to final prediction and monitoring.

---

## Problem Definition: GradeLens

Based on the supervised learning framework, the GradeLens project is defined as follows:

* **Problem Type**: Multi-class Classification
* **Target Variable**: `Performance_Category` (High, Average, At-Risk)
* **Class Balance**: Imbalanced (Majority of students fall into the "Average" class)
* **Success Criteria & Metrics**: Because of class imbalance, we cannot rely on accuracy. We optimize and evaluate our model using the **Macro-averaged F1 Score**, along with Precision and Recall.

### Feature and Target Definitions

#### Target Variable
- **Column:** `Performance_Category`
- **Type:** Multi-class Classification
- **Business Meaning:** The final performance tier of the student (High, Average, At-Risk), helping educators proactively support struggling students.

#### Included Features
**Numerical Features (4):**
- `Attendance_Percent`: Percentage of classes attended (known during the semester).
- `Peer_Score_Given`: Average score the student gave to peers (known during the semester).
- `Peer_Score_Received`: Average score the student received from peers (known during the semester).
- `Assignments_Avg`: Average grade on completed assignments (known during the semester).

**Categorical Features (1):**
- `Department`: The department the student belongs to (e.g., CS, Math) (known from enrollment).

*All included features are valid and strictly available at prediction time (mid-semester or end of semester before final grades).*

#### Excluded Columns
- `StudentID`: Unique identifier, carries no generalizable predictive signal and risks overfitting.

---

## 2. Feature Distribution Analysis (EDA)

Before modeling, an exploratory data analysis (EDA) was performed to inspect feature distributions, skewness, and class imbalance. A Jupyter-style EDA script (`notebooks/eda.py`) was used to generate these findings.

### Numerical Features
- **Attendance_Percent**: Moderately left-skewed (-1.58 skewness), meaning most students have relatively high attendance. No extreme outliers beyond natural variance.
- **Assignments_Avg**: Left-skewed (-0.97 skewness) with a mean around 77%. The values cap naturally at 100%.
- **Peer_Score_Given & Received**: Both are slightly left-skewed, capping at 5.0. 
- *Transformation Decision*: Given that we will be using tree-based models (Random Forest) which are robust to skewness and scaling, we **do not need to apply log transformations** or standard scaling. If we switch to linear models later, scaling will be required.

### Categorical Features
- **Department**: Imbalanced but acceptable. CS dominates (41.6%), followed by Math (31.6%), Biology (13.4%), and Physics (13.4%). No highly rare categories (<1%) that require grouping into an "Other" category.

### Target Distribution Comparison
- **Performance_Category**: The target is heavily imbalanced.
  - Average: 60.6%
  - High: 22.8%
  - At-Risk: 16.6%
- Comparing distributions reveals that **High Performing** students have visibly clustered higher `Assignments_Avg` and `Peer_Score_Received`, confirming these features contain strong predictive signal.

---

# 1. Complete Machine Learning Workflow

## 1. Raw Data Collection

Raw data is the original unprocessed information collected from different sources.

Examples:

* Attendance records
* Assignment submissions
* Peer review scores
* GitHub commits
* Presentation marks

Raw data may contain:

* Missing values
* Duplicate entries
* Incorrect information
* Unstructured data

This stage is important because poor-quality data negatively affects model performance.

---

## 2. Feature Engineering

Feature engineering is the process of converting raw data into useful inputs called features that machine learning models can understand.

### Difference Between Raw Data and Features

| Raw Data             | Features                    |
| -------------------- | --------------------------- |
| Original information | Processed meaningful inputs |
| May be unstructured  | Structured and numerical    |
| Not directly usable  | Used by the ML model        |

### Example

Raw Data:

* Attendance logs
* Submission timestamps
* Peer reviews

Features:

* Attendance percentage
* Average submission delay
* Contribution score

Models learn from features, not directly from raw business meaning.

---

## 3. Model Training

In this stage, the machine learning model learns patterns from the features.

The model:

* Receives input features
* Compares them with expected outputs
* Adjusts internal parameters
* Reduces prediction errors

Example:
Features:

* Attendance percentage
* Team contribution
* Peer feedback

Target Output:

* Final student performance category

The model learns relationships between features and outputs.

---

## 4. Prediction

After training, the model can make predictions on new unseen data.

Example:
Input:

* Attendance: 90%
* Contribution Score: High
* Peer Review: Excellent

Prediction:

* High Performing Student

Predictions help organizations make data-driven decisions.

---

## 5. Evaluation

Evaluation checks how well the model performs.

Common evaluation metrics:

* Accuracy
* Precision
* Recall
* F1 Score
* Confusion Matrix

Evaluation helps identify weaknesses and prevents false confidence.

Visualization tools like Matplotlib and Seaborn help display performance graphs and confusion matrices.

---

## 6. Monitoring

Monitoring means continuously checking model performance after deployment.

Monitoring is important because:

* User behavior changes over time
* Data patterns evolve
* Accuracy may decrease

Without monitoring, models can silently become unreliable.

---

# 2. Real-World Example — Churn Prediction System

## Problem

A company wants to predict which customers are likely to stop using their service.

---

## Raw Data

Examples of raw customer data:

* Login frequency
* Payment history
* Customer complaints
* Usage duration
* Subscription details

---

## Features

Useful features created from raw data:

* Average weekly usage
* Number of complaints
* Days since last login
* Renewal frequency

These features are given to the machine learning model.

---

## What the Model Learns

The model learns patterns such as:

* Customers with low activity may leave
* Frequent complaints increase churn risk
* Irregular payments indicate dissatisfaction

---

## Prediction

The model predicts whether a customer is likely to churn or not.

Example Output:

* Churn Probability: 85%

This helps companies take preventive action.

---

# 3. Failure Scenario

## Concept Drift / Data Drift

A common failure point in machine learning systems is concept drift.

### Scenario

A churn prediction model performs well during testing. After deployment, its accuracy slowly decreases over six months.

### What Is Failing?

The Monitoring Stage is failing because:

* Customer behavior changed over time
* New data patterns are different from training data
* The model is still using old learned patterns

This is called data drift or concept drift.

---

## Why It Happens

Possible reasons:

* Market changes
* New competitors
* User behavior changes
* New application features

As real-world behavior changes, the original model becomes less accurate.

---

## Solution

To solve this problem:

* Continuously monitor model performance
* Detect accuracy drops
* Retrain the model with updated data
* Update features if necessary

Monitoring prevents silent model degradation.

---

# Key Learnings

* Models learn from features, not raw data directly
* Feature engineering strongly affects model success
* Evaluation helps validate reliability
* Monitoring is essential after deployment
* Most ML failures happen due to data and pipeline issues rather than algorithms

---

## Setup Instructions

1. **Python Version**: Python 3.9+ is required.
2. **Create virtual environment**:
   ```bash
   python -m venv venv
   ```
3. **Activate environment**:
   * Mac/Linux:
     ```bash
     source venv/bin/activate
     ```
   * Windows:
     ```bash
     venv\Scripts\activate
     ```
4. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
5. **Run the pipeline**:
   *(Instructions on running data processing and training scripts go here)*
