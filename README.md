# ⚡ DataForge AI — Interactive ML Analysis Platform

> A premium, browser-based Machine Learning analysis tool built with Streamlit. Upload your CSV datasets and run **Clustering**, **Regression**, and **Classification** pipelines with zero code — complete with automated data cleaning, visualizations, and exportable reports.

---

## 🚀 Live Demo Preview

![DataForge AI](https://img.shields.io/badge/Status-Active-brightgreen?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-FF4B4B?style=for-the-badge&logo=streamlit)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange?style=for-the-badge&logo=scikit-learn)

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Project Structure](#-project-structure)
- [Built-In Datasets](#-built-in-datasets)
- [Installation](#-installation)
- [Usage](#-usage)
- [ML Pipeline Details](#-ml-pipeline-details)
- [Tech Stack](#-tech-stack)

---

## 🧠 Overview

**DataForge AI** is an end-to-end machine learning dashboard that lets anyone — data scientists or beginners — run complex ML pipelines through a sleek, dark-themed UI. Simply select a dataset, choose your analysis type, pick your features, and hit **Initialize Pipeline**.

The app handles everything automatically:
- 🧹 Data cleaning & preprocessing
- 📊 Correlation analysis
- 🤖 Model training & evaluation
- 📈 Interactive visualizations
- 📝 Report generation & history

---

## ✨ Features

| Feature | Description |
|---|---|
| 🔄 **Auto Data Cleaning** | Removes duplicates, imputes missing values, encodes categorical variables |
| 📊 **Correlation Matrix** | Visual heatmap of feature relationships before modeling |
| 🤖 **Clustering** | K-Means with Elbow Method + PCA 2D projection |
| 📉 **Regression** | Random Forest Regressor with R², MAE, MSE, RMSE metrics |
| 🏷️ **Classification** | Random Forest Classifier with Accuracy, Precision, Recall, F1 + Confusion Matrix |
| 📝 **Report History** | Save analyst notes + model metrics to a persistent JSON log |
| 🎨 **Premium Dark UI** | Glassmorphism design with gradient accents using Outfit font |

---

## 📁 Project Structure

```
ML Project/
│
├── app.py                  # 🚀 Main Streamlit application
├── generate_data.py        # 📦 Script to regenerate sample datasets
├── requirements.txt        # 📋 Python dependencies
├── reports_db.json         # 🗄️  Saved analysis reports (auto-generated)
│
└── Datasets/               # 📂 CSV datasets folder
    ├── heart_disease.csv       # Classification dataset
    ├── house_prices.csv        # Regression dataset
    ├── mall_customers.csv      # Clustering dataset
    ├── flower_species.csv      # Classification dataset
    └── startup_profit.csv      # Regression dataset
```

---

## 📦 Built-In Datasets

Five ready-to-use synthetic datasets are included, each designed to demonstrate a different ML task:

| Dataset | Task | Features | Target |
|---|---|---|---|
| `heart_disease.csv` | Classification | Age, Cholesterol, Max HR, Sex | Disease (0/1) |
| `house_prices.csv` | Regression | Sq Ft, Bedrooms, Year Built | Price ($) |
| `mall_customers.csv` | Clustering | Income, Spending Score, Age | — |
| `flower_species.csv` | Classification | Petal/Sepal dimensions | Species |
| `startup_profit.csv` | Regression | R&D Spend, Marketing, Admin | Profit ($) |

> You can also add **your own CSV files** into the `Datasets/` folder and they'll appear automatically in the dropdown!

---

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/TarunPh25/ml-project.git
cd ml-project
```

### 2. Create a Virtual Environment (Recommended)

```bash
python -m venv venv
source venv/bin/activate       # macOS / Linux
# venv\Scripts\activate        # Windows
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Generate Sample Datasets (Optional)

If the `Datasets/` folder is empty, run:

```bash
python generate_data.py
```

---

## ▶️ Usage

```bash
streamlit run app.py
```

Then open your browser at **`http://localhost:8501`**.

### Step-by-Step Workflow

1. **Select a Dataset** from the sidebar dropdown
2. **Choose Analysis Type**: Clustering, Regression, or Classification
3. **Configure Features**: Select your input (X) and target (Y) variables
4. Click **🚀 Initialize Pipeline** to run the full ML workflow
5. Review **data transformation summary**, **correlation matrix**, and **model metrics**
6. Add **analyst observations** and **💾 Save Report** to history

---

## 🤖 ML Pipeline Details

### 🔵 Clustering (K-Means)
- Automatically finds the optimal number of clusters using the **Elbow Method**
- Runs final model with `k=3` clusters
- Evaluates quality with **Silhouette Score**
- Visualizes clusters in 2D using **PCA projection**

### 🟢 Regression (Random Forest)
- Uses `RandomForestRegressor` (100 estimators)
- 80/20 train-test split
- Reports: **R² Score**, **MAE**, **MSE**, **RMSE**
- Plots **Actual vs Predicted** scatter chart

### 🟠 Classification (Random Forest)
- Uses `RandomForestClassifier` (100 estimators)
- 80/20 train-test split
- Reports: **Accuracy**, **Precision**, **Recall**, **F1 Score**
- Renders a **Confusion Matrix** heatmap

### 🧹 Auto Data Cleaning
All pipelines run through an automatic preprocessing stage:
1. Drop duplicate rows
2. Impute missing **numeric** values with mean
3. Impute missing **categorical** values with mode
4. Label-encode all categorical feature columns

---

## 🛠️ Tech Stack

| Library | Purpose |
|---|---|
| `streamlit` | Web UI framework |
| `pandas` | Data manipulation |
| `numpy` | Numerical computing |
| `scikit-learn` | ML models & metrics |
| `plotly` | Interactive charts |
| `matplotlib` / `seaborn` | Supporting visualizations |

---

## 📜 License

This project is open source and available under the [MIT License](LICENSE).

---

## 🙋‍♂️ Author

**Tarun Phogat**  
GitHub: [@TarunPh25](https://github.com/TarunPh25)

---

> ⭐ If you found this useful, consider giving it a star on GitHub!
