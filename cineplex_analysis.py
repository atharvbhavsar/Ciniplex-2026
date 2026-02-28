import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans
import xgboost as xgb
import shap
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# ==========================================
# 1. DATA PROCESSING & FEATURE ENGINEERING
# ==========================================
def load_and_clean_data(filepath):
    """Loads dataset, handles missing values, and engineering advanced features."""
    print("Loading Data...")
    df = pd.read_csv(filepath)
    
    print("Handling Missing Values...")
    df.dropna(inplace=True) # Or use fillna depending on dataset
    print(f"Dataset size after cleaning: {len(df)} rows")
    
    print("Feature Engineering...")
    # Fix 'Alone' string issue and convert to int
    df['Number_of_Person'] = df['Number_of_Person'].replace('Alone', 1).astype(int)
    
    # Advanced Feature: Compute true financial value proxy
    df['Estimated_Group_Spend'] = df['Ticket_Price'] * df['Number_of_Person']
    print("Engineered 'Estimated_Group_Spend' feature.")
    
    return df

# ==========================================
# 2. ADVANCED EDA & K-MEANS CLUSTERING
# ==========================================
def perform_eda_and_clustering(df):
    """Generates visualizations, segments customers via K-Means, and creates deep insights."""
    print("Generating EDA Visualizations & Running Unsupervised Clustering...")
    sns.set_theme(style="whitegrid")
    
    # 1. Target Variable Distribution
    plt.figure(figsize=(6,4))
    sns.countplot(x='Purchase_Again', data=df, palette='viridis')
    plt.title("Customer Retention (Purchase Again)")
    plt.savefig('retention_plot.png')
    plt.close()
    
    # 2. Correlation Heatmap
    plt.figure(figsize=(10,6))
    numeric_df = df.select_dtypes(include=[np.number])
    sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig('correlation_heatmap.png')
    plt.close()
    
    # 3. K-Means Customer Segmentation
    print("Applying K-Means Clustering on Spending Demographics...")
    cluster_features = df[['Age', 'Ticket_Price', 'Number_of_Person', 'Estimated_Group_Spend']]
    scaler = StandardScaler()
    cluster_scaled = scaler.fit_transform(cluster_features)
    
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=20)
    df['Customer_Segment'] = kmeans.fit_predict(cluster_scaled)
    
    # 4. Clustering Visualization
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    sns.scatterplot(x='Age', y='Estimated_Group_Spend', hue='Customer_Segment', data=df, palette='Set1', ax=axes[0])
    axes[0].set_title("K-Means Segments: Age vs. Group Spend")
    
    sns.violinplot(x='Customer_Segment', y='Ticket_Price', data=df, palette='Pastel1', ax=axes[1])
    axes[1].set_title("Distribution of Ticket Prices across Segments")
    plt.tight_layout()
    plt.savefig('kmeans_clusters_insights.png')
    plt.close()
    
    # 5. Advanced PairPlot
    print("Generating Advanced PairPlot for Sub-Population Analysis...")
    pair_df = df[['Age', 'Estimated_Group_Spend', 'Ticket_Price', 'Purchase_Again']]
    sns.pairplot(pair_df, hue='Purchase_Again', palette='husl', corner=True)
    plt.savefig('advanced_pairplot.png')
    plt.close()
    
    # 6. Feature Distribution by Target (Added Visualization)
    print("Generating Feature Distributions...")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    sns.histplot(data=df, x='Estimated_Group_Spend', hue='Purchase_Again', kde=True, ax=axes[0])
    axes[0].set_title('Group Spend by Retention')
    
    sns.histplot(data=df, x='Age', hue='Purchase_Again', kde=True, ax=axes[1])
    axes[1].set_title('Age dist by Retention')
    
    sns.countplot(data=df, x='Movie_Genre', hue='Purchase_Again', ax=axes[2])
    axes[2].set_title('Genre impact on Retention')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('feature_distributions.png')
    plt.close()
    
    return df

# ==========================================
# 3. ADVANCED MACHINE LEARNING (XGBOOST & SHAP)
# ==========================================
def train_and_evaluate_model(df):
    """Trains a state-of-the-art classifier with hyper-tuning and explains it with SHAP."""
    """Trains a classification model and evaluates its performance."""
    print("Preparing Data for Modeling...")
    
    # Encode categorical variables
    label_encoders = {}
    for column in df.select_dtypes(include=['object']).columns:
        le = LabelEncoder()
        df[column] = le.fit_transform(df[column])
        label_encoders[column] = le
        
    # Define Features (X) and Target (y)
    X = df.drop('Purchase_Again', axis=1) # Replace with actual target column
    y = df['Purchase_Again']
    
    # Train-Test Split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    '''
    # Feature Scaling (XGBoost doesn't technically need it)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    '''
    
    print("Training Optimized XGBoost Classifier with GridSearch... (Maximizing Accuracy)")
    param_grid = {
        'max_depth': [3, 5, 7, 9],
        'learning_rate': [0.01, 0.05, 0.1, 0.2],
        'n_estimators': [100, 200, 300, 500],
        'subsample': [0.8, 1.0],
        'colsample_bytree': [0.8, 1.0]
    }
    base_xgb = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    grid = RandomizedSearchCV(estimator=base_xgb, param_distributions=param_grid, n_iter=20, cv=5, scoring='accuracy', random_state=42, n_jobs=1)
    grid.fit(X_train, y_train)
    
    model = grid.best_estimator_
    print(f"Optimal Parameters: {grid.best_params_}")
    
    # Evaluation
    print("\\n" + "="*40)
    print("Evaluating Model...")
    y_pred = model.predict(X_test)
    
    print("\\n--- Model Evaluation ---")
    acc = accuracy_score(y_test, y_pred)
    print(f"🎯 Hyper-Tuned Accuracy Score: {acc * 100:.2f}%")
    print("\\nClassification Report:")
    print(classification_report(y_test, y_pred))
    print("="*40 + "\\n")
    
    # Simple explicit feature importance for the standard script
    print("Generating Standard Feature Importance...")
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    plt.figure(figsize=(10, 6))
    plt.title("XGBoost Global Feature Importances")
    plt.bar(range(X.shape[1]), importances[indices], align="center")
    plt.xticks(range(X.shape[1]), X.columns[indices], rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig('feature_importance.png')
    plt.close()
    
    # Advanced EXPLAINABLE AI (XAI) with SHAP
    print("Executing SHAP Explainability Engine...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    
    plt.figure(figsize=(10,6))
    plt.title("SHAP Summary: Directional Feature Impacts on Retention")
    shap.summary_plot(shap_values, X_test, show=False)
    plt.tight_layout()
    plt.savefig('shap_summary.png')
    plt.close()
    
    return model

if __name__ == "__main__":
    filepath = "cinema_hall_ticket_sales.csv" 
    df = load_and_clean_data(filepath)
    df = perform_eda_and_clustering(df)
    train_and_evaluate_model(df)
    print("Pipeline Execution Complete! Winning artifacts generated.")
