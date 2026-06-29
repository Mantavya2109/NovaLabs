# NovaGen Disease Prediction using Machine Learning

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas&logoColor=white)

NovaGen Disease Prediction using Machine Learning is a Python-based healthcare classification project that explores how machine learning can support early disease risk prediction from structured medical data. The project combines data preprocessing, pipeline-based model training, and comparative evaluation across multiple classifiers to identify a strong predictive baseline.

## 🌍 Project Overview

Disease prediction is a high-impact machine learning use case because even small gains in early identification can help prioritize clinical attention and improve outcomes. Traditional rule-based screening can be limited when patterns are complex, high-dimensional, or non-linear. Machine learning helps by learning these patterns directly from historical data and turning them into measurable predictions.

This project demonstrates a practical end-to-end workflow for tabular healthcare data using `pandas` and `scikit-learn`. It is designed to be easy to inspect, compare, and extend, making it suitable for portfolio review and interview discussion.

## ✨ Features

- Loads and inspects the dataset with `pandas`.
- Splits data into training and testing subsets.
- Detects numerical columns with `select_dtypes()`.
- Applies preprocessing with `ColumnTransformer` and `StandardScaler`.
- Uses `Pipeline` to keep preprocessing and modeling consistent.
- Trains and compares multiple classification models.
- Evaluates performance with accuracy, recall, precision, F1-score, and classification report.
- Includes an ensemble voting model for stronger generalization.

## 🔁 Machine Learning Workflow

| Step | Description |
|---|---|
| 1. Load data | The dataset is loaded from a CSV file using `pandas`.
| 2. Define features and target | The target column is separated from the input features.
| 3. Split data | The data is divided into training and testing sets with `train_test_split()`.
| 4. Identify numeric columns | Numerical features are selected using `select_dtypes()`.
| 5. Preprocess data | Numeric columns are scaled using `StandardScaler` inside a `ColumnTransformer`.
| 6. Build pipelines | Preprocessing and model training are combined using `Pipeline`.
| 7. Train models | Multiple classifiers are trained on the same preprocessed data.
| 8. Evaluate models | Predictions are assessed using classification metrics.

## 🤖 Models Used

| Model | Description |
|---|---|
| Logistic Regression | A strong linear baseline for binary classification problems. |
| K-Nearest Neighbors (KNN) | Classifies a sample based on the labels of its nearest neighbors. |
| Random Forest Classifier | An ensemble of decision trees that reduces overfitting and improves stability. |
| Gradient Boosting Classifier | Builds trees sequentially to correct previous errors and capture complex relationships. |
| Soft Voting Classifier | Combines model probabilities and predicts the class with the highest average confidence. |

## 🧹 Data Preprocessing

This project uses a structured preprocessing pipeline to keep the workflow clean and reproducible.

| Component | Purpose |
|---|---|
| `select_dtypes()` | Identifies numerical columns that can be scaled and passed to the models. |
| `ColumnTransformer` | Applies preprocessing only to the selected numeric columns. |
| `StandardScaler` | Standardizes numeric values so each feature contributes more fairly to distance-based and gradient-based models. |
| `Pipeline` | Combines preprocessing and modeling into one reusable object, reducing leakage and simplifying experimentation. |

## 🧠 Ensemble Learning

The project uses a `VotingClassifier` with soft voting to combine Logistic Regression, KNN, and Random Forest. Soft voting averages the predicted probabilities from each estimator, which often produces more balanced predictions than relying on a single model.

This is especially useful in healthcare prediction because different models can capture different patterns in the data:

- Logistic Regression provides a stable linear baseline.
- KNN captures local similarity relationships.
- Random Forest captures non-linear interactions and feature combinations.

By blending them, the ensemble can improve robustness and reduce the risk of depending on one model’s weaknesses.

## 📊 Evaluation Metrics

The models are evaluated using the following metrics:

| Metric | Meaning | Why it matters here |
|---|---|---|
| Accuracy | The percentage of correct predictions overall. | Useful as a general summary, but can be misleading if classes are imbalanced. |
| Recall | The percentage of actual positive cases correctly identified. | Critical for disease prediction because missing a true case can have serious consequences. |
| Precision | The percentage of predicted positive cases that are correct. | Helps measure how often positive alerts are trustworthy. |
| F1-score | The harmonic mean of precision and recall. | Useful when both false positives and false negatives matter. |
| Classification Report | A summary of precision, recall, F1-score, and support per class. | Provides a more complete view of model performance than accuracy alone. |

Recall is especially important in disease prediction because a false negative means an actual patient risk may go undetected. In many healthcare use cases, it is better to flag more possible cases than to overlook a true one.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- scikit-learn
- Jupyter Notebook

## 📁 Project Structure

```text
NovaLabs/
├── Code.py
├── novagen_dataset.csv
├── requirements.txt
└── README.md
```

## 🚀 Installation and Setup

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd NovaLabs
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the project

Open `Code.py` in Jupyter Notebook, JupyterLab, or VS Code and run the cells sequentially.

If you prefer running it as a script, you can execute:

```bash
python Code.py
```

## 🔮 Future Improvements

- Hyperparameter tuning with Grid Search or Random Search.
- Cross-validation for more reliable model comparison.
- Feature engineering to improve predictive power.
- Explainable AI techniques such as SHAP or LIME.
- Model deployment using Flask or FastAPI.

## 🙏 Acknowledgements

- Thanks to the open-source Python data science ecosystem.
- Thanks to the `pandas` and `scikit-learn` communities for the tools that make this workflow possible.
- Thanks to anyone who contributed the dataset or inspired the project direction.

## 👤 Author

**Name:** Your Name Here  
**LinkedIn:** https://www.linkedin.com/in/your-linkedin-profile/  
**GitHub:** https://github.com/your-github-profile
