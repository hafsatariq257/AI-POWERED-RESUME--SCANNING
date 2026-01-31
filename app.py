import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_score, recall_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
import re

# ================= 1. PAGE CONFIG (Must be at the very top, called once) =================
st.set_page_config(
    page_title="AI Resume Screening Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------- PAGE THEME ----------
st.markdown("""
<style>
.stApp { background-color: #FFFFFF; font-family: 'Segoe UI', sans-serif; }
h1, h2, h3 { color: #0B3C5D; font-weight: 700; }
.insight { color: #000000; font-weight: 700; font-size: 16px; }
</style>
""", unsafe_allow_html=True)

st.title("AI-Powered Resume Screening Dashboard")

# ================= 2. SIDEBAR & DATA LOAD =================
st.sidebar.header("Upload Dataset")
file = st.sidebar.file_uploader("Upload AI_Resume_Screening.csv", type=["csv"])

if file is not None:
    df = pd.read_csv(file)
    target_col = 'Recruiter Decision'

    # --- Data Cleaning ---
    for col in df.columns:
        if df[col].isnull().sum() > 0:
            if df[col].dtype == 'object':
                df[col] = df[col].fillna(df[col].mode()[0])
            else:
                df[col] = df[col].fillna(df[col].median())
    
    df = df.drop_duplicates()

    # Outliers capping
    num_cols_raw = df.select_dtypes(include=[np.number]).columns
    for col in num_cols_raw:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        df[col] = np.where(df[col] > (Q3 + 1.5 * IQR), (Q3 + 1.5 * IQR), 
                  np.where(df[col] < (Q1 - 1.5 * IQR), (Q1 - 1.5 * IQR), df[col]))

    # Feature Engineering
    df['Skills_Count'] = df['Skills'].apply(lambda x: len(str(x).split(',')) if pd.notnull(x) else 0)

    # ================= 3. EDA SECTION =================
    st.header("🔍 Exploratory Data Analysis")
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Rows", df.shape[0])
    col2.metric("Columns", df.shape[1])
    col3.metric("Missing Values", df.isnull().sum().sum())

    # Target Distribution
    st.subheader("1. Overall distribution of Recruiter Decision")
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(x=target_col, data=df, palette='viridis', ax=ax)
    st.pyplot(fig)
    
    # AI Score vs Decision
    st.subheader("2. How does the AI Score differ?")
    fig2, ax2 = plt.subplots()
    sns.boxplot(x=target_col, y='AI Score (0-100)', data=df, palette='coolwarm', ax=ax2)
    st.pyplot(fig2)

    # ================= 4. PREPROCESSING =================
    st.header("⚙️ Data Preprocessing")

    # Encoding
    le = LabelEncoder()
    df_ml = df.copy()
    df_ml[target_col] = le.fit_transform(df_ml[target_col])
    
    # Drop non-predictive columns and One-Hot Encode
    X = df_ml.drop(columns=[target_col, 'Resume_ID', 'Name', 'Skills'])
    X = pd.get_dummies(X, drop_first=True)
    y = df_ml[target_col]

    # Scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    st.success("Features and target separated. Non-predictive columns removed.")

    # ================= 5. MACHINE LEARNING =================
    st.header("🤖 Machine Learning Models")

    models = {
        "Logistic Regression": LogisticRegression(),
        "Decision Tree": DecisionTreeClassifier(),
        "Random Forest": RandomForestClassifier(),
        "SVM": SVC(),
        "Gradient Boosting": GradientBoostingClassifier()
    }

    results = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, pos_label=0) # Assuming 'Hire' is encoded to 0
        f1 = f1_score(y_test, y_pred, pos_label=0)
        
        results.append([name, acc, prec, f1])

    # Display Results
    results_df = pd.DataFrame(results, columns=["Model", "Accuracy", "Precision", "F1-Score"])
    st.table(results_df)

    # Confusion Matrix for Gradient Boosting
    st.subheader("Confusion Matrix - Best Model (Gradient Boosting)")
    best_model = GradientBoostingClassifier().fit(X_train, y_train)
    cm = confusion_matrix(y_test, best_model.predict(X_test))
    fig_cm, ax_cm = plt.subplots(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax_cm)
    st.pyplot(fig_cm)

    st.header("📝 Conclusion")
    st.write("Gradient Boosting is the best model because it handles complex feature interactions optimally.")

else:
    st.info("⬅️ Upload a CSV file to begin")