# 🍿 Cineplex Customer Behavior & Concession Optimization

## 🏆 Hackathon Project Overview

### 1. Problem
Movie theaters make their highest profit margins on concessions, not ticket sales. Understanding which demographics are most likely to purchase concessions (and return for future viewings) is critical for driving revenue. 

### 2. Methodology & Assumptions
- **Dataset:** `Cinema Hall Ticket Sales and Customer Behavior`
- **Data Processing:** Addressed missing values and encoded categorical variables (e.g., Seat Type, Movie Genre). Created engineered features such as total estimated spend based on group size.
- **Advanced Customer Segmentation:** Prior to classification, we leveraged an unsupervised **K-Means Clustering** algorithm to segment customers dynamically based on latent behavioral groupings (combining demographic and spend features).
- **Predictive Modeling:** We implement a state-of-the-art **XGBoost Classifier** to accurately predict the likelihood of repeat purchases (`Purchase_Again`). XGBoost provides superior accuracy limits commonly used in elite data science competitions.
- **Explainable AI (XAI):** Rather than standard feature importance, we implemented **SHAP (SHapley Additive exPlanations)**. SHAP uses game theory to calculate the precise, directional impact of every single metric on an individual customer's prediction—giving business stakeholders a transparent look at *how* and *why* the model makes decisions.

### 3. Business Impact & Insights
Our advanced **SHAP Explainable AI** methodology overlaid on the XGBoost classifier mathematically proved that **Group Size** and **Ticket Price** are the strongest predictors of a customer deciding to purchase again. Our **K-Means Segments** further show that high-spend groups are concentrated in younger demographics. 

**Actionable Recommendation to Cineplex:** 
Create bundled "Group Concession Packages" targeting groups of 3+ and provide return-visit incentives for Standard ticket holders to increase retention.

## 🚀 How to Run the Code
1. Install dependencies: `pip install pandas numpy matplotlib seaborn scikit-learn xgboost shap`
2. Run the Jupyter Notebook `cineplex_analysis_advanced.ipynb` to view the end-to-end data pipeline, including K-Means Clustering, XGBoost, and SHAP Explainable AI.

---
*Created for the Cineplex, RBC, and Deloitte judges.*
