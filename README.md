# College Placement Intelligence Platform

A Machine Learning-based web application designed for college Placement Cells and administrators to analyze student placement data, estimate placement outcomes, identify skill gaps, evaluate company eligibility, and support data-driven placement decisions.

Built using Python, Pandas, Scikit-learn, and Streamlit as a B.Tech third-year mini-project.

## Key Features

### 1. Student Data Management
- Bulk student dataset upload using CSV and Excel files.
- Dataset validation and preprocessing.
- Automatic student ID generation when IDs are unavailable.
- Data quality checks and uploaded dataset preview.

### 2. Placement Prediction
- Binary placement prediction using Logistic Regression.
- Placement probability estimation.
- Student support priority classification.
- Student-wise prediction results.

### 3. Placement Intelligence
- Individual student prediction analysis.
- Feature contribution analysis.
- Identification of positive and negative prediction contributors.
- Student-level placement insights.

### 4. What-If Simulator
- Interactive simulation of changes in student attributes.
- Comparison of original and simulated placement probabilities.
- Exploration of hypothetical academic and skill improvements.

### 5. Company Drive Intelligence
- Customizable company eligibility criteria.
- Student-wise eligibility evaluation.
- Identification of eligible and near-eligible students.
- Failed eligibility criteria analysis.
- Skill development suggestions for eligible students.
- Targeted training recommendations for near-eligible students.
- Downloadable company drive reports and student shortlists.

### 6. Student Support and Training Recommendations
- Student support priority analysis.
- Identification of students requiring additional support.
- Academic improvement recommendations.
- Skill development analysis.
- Training priorities based on identified skill gaps.

### 7. Advanced Analytics
- Placement distribution analysis.
- Placement probability distribution.
- Risk and support priority analysis.
- CGPA-based academic analytics.
- Academic performance categories.
- Skill performance and gap analysis.
- Training priority analysis.

### 8. Model Evaluation and Comparison
- Comparison of multiple machine learning models.
- Five-fold cross-validation.
- Accuracy, Precision, Recall, and F1-Score.
- ROC-AUC comparison.
- Confusion matrix.
- Class-wise performance analysis.
- Probability calibration analysis.

### 9. Reports and Downloads
- Downloadable prediction reports.
- Company drive reports.
- Eligible student shortlists.
- Near-eligible student training lists.
- CSV and Excel export support where available.

## Technology Stack

| Category | Technology |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| ML Algorithm | Logistic Regression |
| Model Evaluation | Cross-validation and classification metrics |
| Web Framework | Streamlit |
| Data Visualization | Streamlit Charts, Altair |
| Excel Support | OpenPyXL |
| Model Storage | Pickle |

## Project Structure

```text
College-Placement-Prediction-System/
â”‚
â”œâ”€â”€ app.py
â”œâ”€â”€ README.md
â”œâ”€â”€ requirements.txt
â”œâ”€â”€ .gitignore
â”‚
â”œâ”€â”€ .streamlit/
â”‚   â””â”€â”€ config.toml
â”‚
â”œâ”€â”€ assets/
â”‚
â”œâ”€â”€ data/
â”‚   â”œâ”€â”€ raw/
â”‚   â””â”€â”€ processed/
â”‚
â”œâ”€â”€ models/
â”‚
â”œâ”€â”€ reports/
â”‚   â””â”€â”€ model_evaluation.json
â”‚
â”œâ”€â”€ src/
â”‚   â”œâ”€â”€ __init__.py
â”‚   â”œâ”€â”€ analytics.py
â”‚   â”œâ”€â”€ company_drive.py
â”‚   â”œâ”€â”€ data_preprocessing.py
â”‚   â”œâ”€â”€ data_quality.py
â”‚   â”œâ”€â”€ explainability.py
â”‚   â”œâ”€â”€ generate_dataset.py
â”‚   â”œâ”€â”€ predict.py
â”‚   â”œâ”€â”€ training_recommendations.py
â”‚   â””â”€â”€ train_model.py
â”‚
â”œâ”€â”€ test_analytics.py
â””â”€â”€ test_recommendations.py
```

## âš™ï¸ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/2028-divya/College-Placement-Prediction-System.git
```

### 2. Navigate to the project directory

```bash
cd College-Placement-Prediction-System
```

### 3. Create a virtual environment

```bash
py -m venv .venv
```

### 4. Activate the virtual environment

For Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```powershell
py -m pip install -r requirements.txt
```

### 6. Generate the dataset

```powershell
py src/generate_dataset.py
```

### 7. Preprocess the dataset

```powershell
py src/data_preprocessing.py
```

### 8. Train the machine learning model

```powershell
py src/train_model.py
```

### 9. Run the application

```powershell
py -m streamlit run app.py
```

The application will open in your default web browser.

## Machine Learning Approach

The system uses supervised machine learning to estimate student placement outcomes.

### Prediction Algorithm

**Logistic Regression** is used as the primary binary classification algorithm.

The model predicts two possible outcomes:

- Placed
- Not Placed

It also generates placement probability estimates that help administrators analyze student placement trends.

### Model Evaluation

The project includes model comparison using five-fold cross-validation and evaluates performance through:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Confusion Matrix
- Class-wise Performance
- Probability Calibration Analysis

The model comparison process helps evaluate candidate algorithms before selecting the primary prediction model.

## Dashboard Pages

The application contains nine main dashboard pages:

1. **Overview** â€“ Placement indicators, management summary, and analytics.
2. **Company Drive Intelligence** â€“ Company eligibility analysis and student shortlisting.
3. **Placement Intelligence** â€“ Individual student predictions and contributing factors.
4. **What-If Simulator** â€“ Hypothetical student attribute simulations.
5. **Student Support** â€“ Identification of students requiring additional support.
6. **Training Recommendations** â€“ Academic and skill development recommendations.
7. **Academic Analytics** â€“ CGPA distribution and academic performance analysis.
8. **Skill Gap Analytics** â€“ Skill performance, gaps, and training priorities.
9. **Model Performance** â€“ Model comparison, evaluation metrics, and calibration analysis.

## âš ï¸ Important Disclaimer and Limitations

- The current dataset contains synthetically generated student records for development and demonstration purposes.
- Model performance on synthetic data does not establish real-world placement prediction accuracy.
- Placement probabilities are model estimates, not guaranteed placement outcomes.
- Company eligibility is evaluated using configurable rule-based criteria and is separate from machine learning predictions.
- Skill development suggestions and training recommendations are rule-based.
- What-if simulations represent hypothetical scenarios and do not guarantee actual improvements in placement outcomes.
- The system is designed to support placement-cell decisions, not replace human judgment.
- Real institutional placement data and further validation would be required before practical institutional deployment.

## Project Objective

The objective of this project is to develop an intelligent placement analytics platform that helps college Placement Cells and administrators:

- Analyze student placement trends.
- Estimate placement outcomes using machine learning.
- Identify students who may benefit from additional support.
- Analyze academic and technical skill gaps.
- Evaluate company-specific eligibility.
- Generate actionable placement-related insights.

**Project:** B.Tech Third-Year Mini-Project
**Repository:** [College Placement Prediction System](https://github.com/2028-divya/College-Placement-Prediction-System)