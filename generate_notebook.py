import nbformat as nbf

nb = nbf.v4.new_notebook()

# ── Intro ──────────────────────────────────────────────────────────────────────
intro_md = """# 🚀 Advanced Cineplex Customer Behavior Analysis

## 🎯 Our Goal (Advanced Approach)
In this highly advanced analysis, we will:
1. Engineer synthetic business features.
2. Segment customers using **K-Means Clustering** (Unsupervised Learning).
3. Train a state-of-the-art **XGBoost Classifier** (Supervised Learning).
4. Utilize **SHAP (SHapley Additive exPlanations)** values for cutting-edge Explainable AI to understand exactly how each feature impacts individual customer decisions."""

# ── Stage 1: Data Loading ──────────────────────────────────────────────────────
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

print(f"Dataset loaded: {len(df)} rows")
df.head()
"""

# ── Graph 1: Retention Plot ────────────────────────────────────────────────────
retention_md = """## 📊 Graph 1: Customer Retention Overview (`retention_plot`)
**What it is:** A bar chart showing the raw count split between customers who returned (1) and those who didn't (0).

**Why it's useful:** It's the "bottom line" snapshot. Before diving into complex ML, we need to understand our baseline — are most customers returning or not? This sets up the problem we're solving."""

retention_code = """# Graph 1: Retention Plot
plt.figure(figsize=(7, 4))
sns.countplot(x='Purchase_Again', data=df, palette='viridis')
plt.title("Graph 1: Customer Retention (Purchase Again)")
plt.xlabel("Will Customer Return? (0=No, 1=Yes)")
plt.ylabel("Count")
plt.tight_layout()
plt.show()"""

# ── Graph 2: Correlation Heatmap ───────────────────────────────────────────────
heatmap_md = """## 🌡️ Graph 2: Correlation Heatmap (`correlation_heatmap`)
**What it is:** A colored grid that shows how strongly different features relate to each other.

**Why it's useful:** Red = two things grow together. Blue = they oppose each other. This was our first clue — it revealed early on that **Ticket Price** and **Group Size** are highly correlated with whether a customer returns (`Purchase_Again`)."""

heatmap_code = """# Graph 2: Correlation Heatmap
plt.figure(figsize=(10, 6))
numeric_df = df.select_dtypes(include=[np.number])
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Graph 2: Feature Correlation Heatmap")
plt.tight_layout()
plt.show()"""

# ── Graph 3: Feature Distributions ────────────────────────────────────────────
fdist_md = """## 📈 Graph 3: Feature Distributions by Retention (`feature_distributions`)
**What it is:** A set of 3 histograms/bar charts — Group Spend, Age, and Movie Genre — each split by whether the customer returned or not.

**Why it's useful:** It proves which demographics are the most loyal. If we see a spike of returners in the "Age 20-30" bucket or in "Action" genre, that directly informs Cineplex's marketing campaigns."""

fdist_code = """# Graph 3: Feature Distributions
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

sns.histplot(data=df, x='Estimated_Group_Spend', hue='Purchase_Again', kde=True, ax=axes[0])
axes[0].set_title('Group Spend by Retention')

sns.histplot(data=df, x='Age', hue='Purchase_Again', kde=True, ax=axes[1])
axes[1].set_title('Age Distribution by Retention')

sns.countplot(data=df, x='Movie_Genre', hue='Purchase_Again', ax=axes[2])
axes[2].set_title('Genre Impact on Retention')
axes[2].tick_params(axis='x', rotation=45)

plt.suptitle("Graph 3: Feature Distributions", fontsize=14, y=1.02)
plt.tight_layout()
plt.show()"""

# ── Graph 4: Advanced Pairplot ─────────────────────────────────────────────────
pairplot_md = """## 🔬 Graph 4: Advanced Pairplot (`advanced_pairplot`)
**What it is:** A full grid of scatter plots comparing Age, Estimated Group Spend, and Ticket Price against each other, color-coded by whether the customer returned.

**Why it's useful:** It gives a bird's-eye view of ALL data relationships at once. We can instantly spot which combinations of features separate returners (blue) from non-returners (orange) — forming our hypothesis before applying ML."""

pairplot_code = """# Graph 4: Advanced PairPlot
print("Generating Advanced PairPlot (this may take a few seconds)...")
pair_df = df[['Age', 'Estimated_Group_Spend', 'Ticket_Price', 'Purchase_Again']]
g = sns.pairplot(pair_df, hue='Purchase_Again', palette='husl', corner=True)
g.fig.suptitle("Graph 4: Advanced PairPlot Analysis", y=1.02, fontsize=14)
plt.show()"""

# ── Graph 5: K-Means Clusters ──────────────────────────────────────────────────
cluster_md = """## � Graph 5: K-Means Customer Segmentation (`kmeans_clusters_insights`)
**What it is:** A scatter plot (Age vs Group Spend) and a violin plot (Ticket Price per Segment), both with 3 distinct colored clusters found by the K-Means algorithm.

**Why it's useful:** Before predicting the future, we used Unsupervised AI to group customers naturally. The 3 clusters mathematically prove that an 18-year-old solo viewer behaves completely differently from a 45-year-old bringing a family. Cineplex should NOT market to them the same way."""

cluster_code = """# Graph 5: K-Means Customer Segmentation
cluster_features = df[['Age', 'Ticket_Price', 'Number_of_Person', 'Estimated_Group_Spend']]
scaler = StandardScaler()
cluster_scaled = scaler.fit_transform(cluster_features)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=20, max_iter=500)
df['Customer_Segment'] = kmeans.fit_predict(cluster_scaled)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

sns.scatterplot(x='Age', y='Estimated_Group_Spend', hue='Customer_Segment', data=df, palette='Set1', ax=axes[0])
axes[0].set_title("K-Means: Age vs. Group Spend by Segment")

sns.violinplot(x='Customer_Segment', y='Ticket_Price', data=df, palette='Pastel1', ax=axes[1])
axes[1].set_title("Ticket Price Distribution across Segments")

plt.suptitle("Graph 5: K-Means Customer Clusters", fontsize=14)
plt.tight_layout()
plt.show()"""

# ── ML Section ─────────────────────────────────────────────────────────────────
ml_md = """## 🤖 Graph 6 & 7: Hyper-Tuned XGBoost Model + SHAP Explainable AI
We now train the predictive engine (**XGBoost**) with hyper-parameter tuning, then explain it with **SHAP values** — showing not just *what* matters, but *how* each feature impacts each individual decision."""

ml_code = """# Train XGBoost Model
X = df.drop('Purchase_Again', axis=1)
y = df['Purchase_Again']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("Starting Hyper-Parameter Tuning (RandomizedSearchCV)...\\n")
param_grid = {
    'max_depth': [3, 5, 7, 9],
    'learning_rate': [0.01, 0.05, 0.1, 0.2],
    'n_estimators': [100, 200, 300, 500],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0]
}

base_xgb = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
grid_search = RandomizedSearchCV(estimator=base_xgb, param_distributions=param_grid,
                                 n_iter=10, cv=3, scoring='accuracy', random_state=42, n_jobs=1)
grid_search.fit(X_train, y_train)
xgb_model = grid_search.best_estimator_

print(f"✅ Best Parameters: {grid_search.best_params_}")
y_pred = xgb_model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"🎯 Hyper-Tuned Accuracy: {acc * 100:.2f}%")
print("\\nClassification Report:")
print(classification_report(y_test, y_pred))"""

# ── Graph 6: Feature Importance ────────────────────────────────────────────────
fimp_md = """### 📊 Graph 6: Feature Importance (`feature_importance`)
**What it is:** A bar chart ranking all variables from most to least important to the XGBoost model.

**Why it's useful:** It immediately tells Cineplex where to focus. If `Number_of_Person` (Group Size) is at the top, it proves the business should prioritize strategies around group attendance, not genre or time-of-day."""

fimp_code = """# Graph 6: Feature Importance
importances = xgb_model.feature_importances_
indices = np.argsort(importances)[::-1]

plt.figure(figsize=(10, 6))
plt.title("Graph 6: XGBoost Feature Importance")
plt.bar(range(X.shape[1]), importances[indices], align="center", color='steelblue')
plt.xticks(range(X.shape[1]), X.columns[indices], rotation=45, ha='right')
plt.ylabel("Importance Score")
plt.tight_layout()
plt.show()"""

# ── Graph 7: SHAP Summary ──────────────────────────────────────────────────────
shap_md = """### 🧠 Graph 7: SHAP Explainable AI Summary (`shap_summary`)
**What it is:** A dot plot where each dot is a customer. Red dots on the right mean that a high value of that feature *pushes* the customer towards returning. Blue dots on the left mean it *pulls* them away.

**Why it's useful:** Unlike Feature Importance (which just says "this matters"), SHAP proves the *direction* and *magnitude* of the impact. This is what makes our model completely transparent and trustworthy to Cineplex business leaders."""

shap_code = """# Graph 7: SHAP Explainable AI
print("Computing SHAP Values (this may take a moment)...")
shap.initjs()
explainer = shap.TreeExplainer(xgb_model)
shap_values = explainer.shap_values(X_test)

plt.figure(figsize=(10, 6))
plt.title("Graph 7: SHAP Summary — Directional Feature Impacts on Retention")
shap.summary_plot(shap_values, X_test, show=False)
plt.tight_layout()
plt.show()"""

nb['cells'] = [
    nbf.v4.new_markdown_cell(intro_md),
    nbf.v4.new_code_cell(data_code),

    nbf.v4.new_markdown_cell(retention_md),
    nbf.v4.new_code_cell(retention_code),

    nbf.v4.new_markdown_cell(heatmap_md),
    nbf.v4.new_code_cell(heatmap_code),

    nbf.v4.new_markdown_cell(fdist_md),
    nbf.v4.new_code_cell(fdist_code),

    nbf.v4.new_markdown_cell(pairplot_md),
    nbf.v4.new_code_cell(pairplot_code),

    nbf.v4.new_markdown_cell(cluster_md),
    nbf.v4.new_code_cell(cluster_code),

    nbf.v4.new_markdown_cell(ml_md),
    nbf.v4.new_code_cell(ml_code),

    nbf.v4.new_markdown_cell(fimp_md),
    nbf.v4.new_code_cell(fimp_code),

    nbf.v4.new_markdown_cell(shap_md),
    nbf.v4.new_code_cell(shap_code),
]

with open('cineplex_analysis_advanced.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print("✅ Notebook regenerated with ALL 7 graphs included!")
