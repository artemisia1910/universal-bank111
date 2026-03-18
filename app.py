
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc, confusion_matrix
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Universal Bank Dashboard", layout="wide")

st.title("💼 Universal Bank - Personal Loan AI Dashboard")

data = pd.read_csv("train_data.csv")

st.header("📊 Descriptive Analytics")
st.write("Dataset Snapshot")
st.dataframe(data.head())

st.write("Summary Statistics")
st.dataframe(data.describe())

# Features
X = data.drop(columns=["Personal Loan", "ID", "ZIP Code"], errors='ignore')
y = data["Personal Loan"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

models = {
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),
    "Gradient Boosting": GradientBoostingClassifier()
}

results = []
plt.figure()

st.header("🤖 Model Performance")

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:,1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    results.append([name, acc, prec, rec, f1])

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.plot(fpr, tpr, label=name)

results_df = pd.DataFrame(results, columns=["Model", "Accuracy", "Precision", "Recall", "F1 Score"])
st.dataframe(results_df)

plt.plot([0,1],[0,1],'--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve (All Models)")
plt.legend()
st.pyplot(plt)

# Confusion Matrix
st.header("📉 Confusion Matrix (Random Forest)")

rf = RandomForestClassifier()
rf.fit(X_train, y_train)
cm = confusion_matrix(y_test, rf.predict(X_test))

fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
st.pyplot(fig)

st.caption("This shows correct vs incorrect predictions. Aim: maximize true positives and minimize false positives.")

# Upload prediction
st.header("📤 Upload Test Data for Prediction")
uploaded = st.file_uploader("Upload CSV", type=["csv"])

if uploaded:
    test = pd.read_csv(uploaded)
    preds = rf.predict(test.drop(columns=["ID", "ZIP Code"], errors='ignore'))
    test["Predicted Personal Loan"] = preds
    st.dataframe(test.head())

    csv = test.to_csv(index=False).encode('utf-8')
    st.download_button("Download Predictions", csv, "predictions.csv")
