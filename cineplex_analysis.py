import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# ==========================================
# 1. DATA PROCESSING
# ==========================================
def load_and_clean_data(filepath):
    """Loads dataset, handles missing values, and performs basic cleaning."""
    print("Loading Data...")
    df = pd.read_csv(filepath)
    
    print("Handling Missing Values...")
    df.dropna(inplace=True) # Or use fillna depending on dataset
    print(f"Dataset size after cleaning: {len(df)} rows")
    
    print("Feature Engineering...")
    # Fix 'Alone' string issue and convert to int
    df['Number_of_Person'] = df['Number_of_Person'].replace('Alone', 1).astype(int)
    # df['Total_Spend'] = df['Ticket_Price'] * df['Number_of_Person']
    
    return df

# ==========================================
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================
def perform_eda(df):
    """Generates visualizations and insights."""
    print("Generating EDA Visualizations...")
    sns.set_theme(style="whitegrid")
    
    # Target Variable Distribution
    plt.figure(figsize=(6,4))
    sns.countplot(x='Purchase_Again', data=df, palette='viridis')
    plt.title("Customer Retention (Purchase Again)")
    plt.savefig('retention_plot.png')
    plt.close()
    
    # Correlation Heatmap
    plt.figure(figsize=(10,6))
    numeric_df = df.select_dtypes(include=[np.number])
    sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Feature Correlation Heatmap")
    plt.savefig('correlation_heatmap.png')
    plt.close()

# ==========================================
# 3. MACHINE LEARNING MODEL
# ==========================================
def train_and_evaluate_model(df):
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
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Feature Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("Training Random Forest Classifier...")
    # Using Random Forest because it is highly interpretable (Feature Importance)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    # Evaluation
    print("\n" + "="*40)
    print("Evaluating Model...")
    y_pred = model.predict(X_test_scaled)
    
    print("\n--- Model Evaluation ---")
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy Score: {acc * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    print("="*40 + "\n")
    
    # Feature Importance (Explainable AI for the Judges)
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    plt.figure(figsize=(10, 6))
    plt.title("Feature Importances (Why the model made its choice)")
    plt.bar(range(X.shape[1]), importances[indices], align="center")
    plt.xticks(range(X.shape[1]), X.columns[indices], rotation=90)
    plt.tight_layout()
    plt.savefig('feature_importance.png')
    plt.close()
    
    return model

if __name__ == "__main__":
    filepath = "cinema_hall_ticket_sales.csv"  # <-- Update this when the data is downloaded
    df = load_and_clean_data(filepath)
    perform_eda(df)
    train_and_evaluate_model(df)
    print("Pipeline ready! Dataset processed.")
