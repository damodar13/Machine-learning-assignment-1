# Machine-learning-assignment-1
# Titanic Survival Prediction — End-to-End Machine Learning Project

## 📌 Project Overview
This project builds an end-to-end supervised Machine Learning pipeline using `scikit-learn` to predict passenger survival on the RMS Titanic. It demonstrates exploratory data analysis (EDA), leakage-free data preprocessing using `ColumnTransformer`, model training with a unified `Pipeline`, and classification performance evaluation.

## 📊 Dataset
* **Dataset Name:** Titanic - Machine Learning from Disaster
* **Source:** [Download from Kaggle](https://www.kaggle.com/competitions/titanic/data) *(Note: Raw dataset files are not uploaded to this repository as per best practices).*
* **Problem Type:** Supervised Learning — Binary Classification
* **Target Variable:** `Survived` (`0` = Did Not Survive, `1` = Survived)
* **Features Used:**
  * **Numerical:** `Age`, `SibSp` (siblings/spouses aboard), `Parch` (parents/children aboard), `Fare`
  * **Nominal Categorical:** `Sex`, `Embarked` (port of embarkation)
  * **Ordinal Categorical:** `Pclass` (ticket class: 1st, 2nd, 3rd)

## 🧠 Key Concepts Covered (Part 1 Summary)
* **AI vs. ML vs. DL:** Artificial Intelligence (AI) is the broad science of simulating human intelligence; Machine Learning (ML) is a subset of AI where algorithms learn patterns from data; Deep Learning (DL) is a subset of ML using multi-layered neural networks.
* **Preventing Data Leakage:** Data is split into **80% training and 20% testing** *before* applying any transformations so test set statistics never influence model training.

## 🛠️ Methodology & Pipeline Architecture
1. **Exploratory Data Analysis (EDA):** Inspected dataset shape (`891 rows × 12 columns`), data types, missing values (`Age`, `Cabin`, `Embarked`), and visual distributions (survival by gender, age histogram, and feature correlation heatmap).
2. **Preprocessing (`ColumnTransformer`):**
   * **Numerical Pipeline:** `SimpleImputer(strategy="median")` → `StandardScaler()`
   * **Nominal Pipeline:** `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore")`
   * **Ordinal Pipeline:** `SimpleImputer(strategy="most_frequent")` → `OrdinalEncoder()`
3. **Model Selection:** Evaluated Logistic Regression, K-Nearest Neighbors, and Random Forest. Selected **Random Forest Classifier** (`max_depth=6`, `random_state=42`) for its ability to capture non-linear interactions between passenger class, age, and gender.

## 📈 Model Evaluation & Results
* **Accuracy:** 81.56% (0.8156)
* **Precision:** 87.50% (0.8750)
* **Recall:** 60.87% (0.6087)
* **F1-Score:** 71.79% (0.7179) 

### Interpretation
* **Strengths:** The model generalizes well on unseen test data, outperforming baseline majority-class guessing (~61.6%) by nearly 20%.
* **Limitations:** Recall is lower than precision, meaning the model occasionally misses actual survivors among third-class male passengers or records where missing `Age` values were median-imputed.
* **Future Improvements:** Engineer a `FamilySize` feature (`SibSp + Parch + 1`), extract passenger titles (`Mr.`, `Mrs.`, `Master`) from `Name` for smarter age imputation, and tune hyperparameters with `GridSearchCV`.

## 🚀 How to Run This Project
1. Clone this repository:
   ```bash
   git clone <your-github-repo-url>
   
2. Download train.csv from the Kaggle Titanic Competition and place it in the project folder.
3.Install dependencies:
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
4. Open notebook.ipynb and run all cells.
## Project Write-Up
* Problem Solved: Built a reproducible classification pipeline to predict passenger survival based on demographic and ticket details.
* Interesting Insight: Passenger gender and ticket class had the strongest correlation with survival—women and first-class passengers survived at significantly higher rates than third-class men.
* Surprising Takeaway: Wrapping imputation, scaling, and encoding inside scikit-learn's ColumnTransformer and Pipeline prevents subtle data leakage while keeping the entire workflow clean and production-ready.
* 
