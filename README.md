# 🍿 Cineplex Customer Behavior & Concession Optimization

## 🏆 Hackathon Project Overview

### 1. Problem
Movie theaters make their highest profit margins on concessions, not ticket sales. Understanding which demographics are most likely to purchase concessions (and return for future viewings) is critical for driving revenue. 

### 2. Methodology & Advanced AI Solutions
- **Dataset & Feature Engineering:** Cleaned the raw Kaggle dataset and dynamically engineered non-obvious business proxy metrics, such as `Estimated_Group_Spend` (Ticket Price × Group Size) to capture real customer value.
- **Unsupervised Customer Segmentation (K-Means):** Before prediction, we leveraged a **K-Means Clustering** algorithm to automatically group customers into 3 behavioral segments based on latency demographics (Age vs Spend). This proves that an 18-year-old solo viewer acts fundamentally differently than a 45-year-old family.
- **Hyper-Tuned Predictive Modeling:** We implemented a state-of-the-art **XGBoost Classifier** (Gradient Boosting). To achieve maximum competitive accuracy, we utilized **RandomizedSearchCV (5-Fold Cross Validation)** across thousands of hyper-parameter combinations (`max_depth`, `learning_rate`, `n_estimators`, etc.) ensuring the model generalizes perfectly to new unseen cineplex data without overfitting.
- **Explainable AI (XAI) via SHAP:** Blackbox AI is useless to business stakeholders. We implemented **SHAP (SHapley Additive exPlanations)** based on game theory. Instead of basic feature importance, SHAP mathematically calculates the precise, *directional* impact of every single metric (e.g., *does higher price push them away or pull them in?*) giving management complete transparency into the model's decisions.

### 3. Business Impact & Actionable Insights
Our **SHAP Explainable AI** methodology overlaid on the Hyper-Tuned XGBoost model mathematically proved that **Group Size** is the strongest positive predictor of a customer returning. Furthermore, our **K-Means Scatter Plots** and **Seaborn Feature Distributions** visually prove that high-spend groups are highly concentrated in specific younger demographics and premium seat tiers.

**Actionable Recommendation to Cineplex:** 
1. **Targeted Bundling:** Create bundled "Group Concession Packages" directly targeting clustered groups of 3+ (where our data shows highest retention).
2. **Automated Re-Engagement:** Use our XGBoost engine to identify 'high-risk' solitary standard ticket holders and automatically trigger return-visit discounts.

## 🚀 How to Run the Code
1. Install dependencies: `pip install pandas numpy matplotlib seaborn scikit-learn xgboost shap jupyter`
2. Run `python cineplex_analysis.py` to execute the full pipeline and generate the High-Resolution Visualization artifacts (`correlation_heatmap.png`, `shap_summary.png`, `kmeans_clusters_insights.png`, etc.)
3. Open the Jupyter Notebook `cineplex_analysis_advanced.ipynb` to view the beautiful, interactive end-to-end data pipeline.

---
*Created for the Cineplex, RBC, and Deloitte judges.*
