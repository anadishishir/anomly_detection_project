Financial Anomly Detection System
An Unsupervised-to-Supervised ML Pipeline for Financial Anomaly Detection
Project OverviewFinancial datasets are notoriously imbalanced ($0.17\%$ fraud rate). In real-world production environments, verified "Gold Labels" are often unavailable or delayed.This project implements a Hybrid Semi-Supervised Architecture that bootstraps its own intelligence:
The Scout (Unsupervised): Uses Isolation Forest to identify the most anomalous $1\%$ of transactions, generating "Silver Labels."
The Expert (Supervised): A high-performance XGBoost Classifier trained on these Silver Labels to refine the decision boundary and reduce False Positives.

Tech Stack & Tools
Language: Python 3.x
Machine Learning: Scikit-Learn (Isolation Forest, RobustScaler, RandomizedSearchCV), XGBoost.
Data Analysis: Pandas, NumPy, Matplotlib, Seaborn.
Environment: Jupyter Notebook 
Key Engineering Features
Robust Preprocessing: Utilized RobustScaler to handle extreme financial outliers without distorting the feature space.
Label Propagation: Implemented a binary mapping strategy to convert anomaly scores into a supervised training signal.
Hyperparameter Optimization: Used RandomizedSearchCV to tune the XGBoost refiner, maximizing the AUPRC (Area Under Precision-Recall Curve).
Production Pipeline: Automated data extraction from data/raw/ to data/processed/ using Python's zipfile library.
Folder Structure
├── data/
│   ├── raw/             
│   └── processed/       
├── notebooks/
│   └── fraud_pipeline.ipynb
├── requirements.txt
└── README.md
Performance Metric: Why AUPRC?In Fintech, Accuracy is a vanity metric. Because the data is so imbalanced, a model that predicts "Safe" for everything would be $99.8\%$ accurate but catch $0$ fraud. This project optimizes for Precision-Recall, ensuring we catch fraud while minimizing the impact on legitimate customers.
Installation & UsageClone the Repo:Bashgit clone https://github.com/your-username/hybrid-fraud-detection.git
Install Dependencies:Bashpip install -r requirements.txt
Data Setup: Ensure your creditcard.zip is in the data/raw/ folder.Run: Open the Jupyter Notebook and execute all cells. The pipeline will automatically unzip and process the data.