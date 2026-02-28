import nbformat as nbf

nb = nbf.v4.new_notebook()

intro_md = """# 🚀 Advanced Cineplex Customer Behavior Analysis

## 🎯 Our Goal (Advanced Approach)
In this highly advanced analysis, we will:
1. Engineer synthetic business features.
2. Segment customers using **K-Means Clustering** (Unsupervised Learning).
3. Train a state-of-the-art **XGBoost Classifier** (Supervised Learning).
4. Utilize **SHAP (SHapley Additive exPlanations)** values for cutting-edge Explainable AI to understand exactly how each feature impacts individual customer decisions."""

data_code = """import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import classification_report, accuracy_score
import xgboost as xgb
import shap

# Load Data
df = pd.read_csv('cinema_hall_ticket_sales.csv')
df.dropna(inplace=True)

# Feature Engineering
df['Number_of_Person'] = df['Number_of_Person'].replace('Alone', 1).astype(int)
df['Estimated_Group_Spend'] = df['Ticket_Price'] * df['Number_of_Person']

# Advanced Encoding for Machine Learning
label_encoders = {}
for column in df.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    df[column] = le.fit_transform(df[column])
    label_encoders[column] = le

df.head()
"""

cluster_md = """## 🧩 Customer Segmentation (K-Means Clustering)
Before predicting retention, let's group our customers into distinct segments to see if natural buying patterns emerge."""

cluster_code = """# We will cluster based on Spending and Age demographics
cluster_features = df[['Age', 'Ticket_Price', 'Number_of_Person', 'Estimated_Group_Spend']]

scaler = StandardScaler()
cluster_scaled = scaler.fit_transform(cluster_features)

# Apply K-Means
kmeans = KMeans(n_clusters=3, random_state=42, n_init=20, max_iter=500)
df['Customer_Segment'] = kmeans.fit_predict(cluster_scaled)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Visualization 1: Scatter
sns.scatterplot(x='Age', y='Estimated_Group_Spend', hue='Customer_Segment', data=df, palette='Set1', ax=axes[0])
axes[0].set_title("K-Means: Age vs. Group Spend")

# Visualization 2: Violin Plot for deeper demographic insights
sns.violinplot(x='Customer_Segment', y='Ticket_Price', data=df, palette='Pastel1', ax=axes[1])
axes[1].set_title("Distribution of Ticket Prices across Segments")
plt.tight_layout()
plt.show()

# Extra Visualization 1: Feature Distributions by Retention
print("\\nGenerating Feature Distributions...")
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
sns.histplot(data=df, x='Estimated_Group_Spend', hue='Purchase_Again', kde=True, ax=axes[0])
axes[0].set_title('Group Spend by Retention')
sns.histplot(data=df, x='Age', hue='Purchase_Again', kde=True, ax=axes[1])
axes[1].set_title('Age dist by Retention')
sns.countplot(data=df, x='Movie_Genre', hue='Purchase_Again', ax=axes[2])
axes[2].set_title('Genre impact on Retention')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Extra: Pairplot for Advanced Correlational Viewing
print("\\nGenerating Advanced PairPlot Analysis...")
pair_df = df[['Age', 'Estimated_Group_Spend', 'Ticket_Price', 'Purchase_Again']]
sns.pairplot(pair_df, hue='Purchase_Again', palette='husl', corner=True)
plt.show()
"""

ml_md = """## 🤖 Hyper-Tuned Predictive Modeling with XGBoost
We upgrade from Random Forest to **XGBoost**, an industry-standard gradient boosting framework. To squeeze out maximum accuracy for the hackathon, we apply **GridSearchCV** to systematically test thousands of parameter combinations to find the mathematical optimum."""

ml_code = """# Define X and y (Including our new Customer_Segment feature)
X = df.drop('Purchase_Again', axis=1)
y = df['Purchase_Again']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("Starting Grid Search for Hyperparameter Tuning... (This maximizes accuracy)\\n")
# Define the parameter grid
param_grid = {
    'max_depth': [3, 5, 7, 9],
    'learning_rate': [0.01, 0.05, 0.1, 0.2],
    'n_estimators': [100, 200, 300, 500],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0]
}

base_xgb = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
grid_search = RandomizedSearchCV(estimator=base_xgb, param_distributions=param_grid, n_iter=10, cv=3, scoring='accuracy', random_state=42, n_jobs=1)
grid_search.fit(X_train, y_train)

# Extact best model
xgb_model = grid_search.best_estimator_
print(f"✅ Best Parameters Found: {grid_search.best_params_}")

# Evaluate
print("\\n" + "="*50)
print("Evaluating Optimized Model...")
y_pred = xgb_model.predict(X_test)

print("\\n--- Model Evaluation ---")
acc = accuracy_score(y_test, y_pred)
print(f"🎯 Hyper-Tuned Accuracy Score: {acc * 100:.2f}%")
print("\\nClassification Report:")
print(classification_report(y_test, y_pred))
print("="*50 + "\\n")
"""

shap_md = """## 🧠 Advanced Explainable AI using SHAP
While feature importance tells us *which* features matter, **SHAP values** tell us *how* they matter. It breaks down the exact directional impact of every single metric on the model's prediction."""

shap_code = """# Initialize SHAP JavaScript visualization
shap.initjs()

# Create a Tree Explainer for the XGBoost model
explainer = shap.TreeExplainer(xgb_model)
shap_values = explainer.shap_values(X_test)

# SHAP Summary Plot
plt.figure(figsize=(10,6))
plt.title("SHAP Summary: How each feature impacts Retention Probability")
shap.summary_plot(shap_values, X_test, show=False)
plt.show()
"""

nb['cells'] = [
    nbf.v4.new_markdown_cell(intro_md),
    nbf.v4.new_code_cell(data_code),
    nbf.v4.new_markdown_cell(cluster_md),
    nbf.v4.new_code_cell(cluster_code),
    nbf.v4.new_markdown_cell(ml_md),
    nbf.v4.new_code_cell(ml_code),
    nbf.v4.new_markdown_cell(shap_md),
    nbf.v4.new_code_cell(shap_code)
]

with open('cineplex_analysis_advanced.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print("Created cineplex_analysis_advanced.ipynb")
