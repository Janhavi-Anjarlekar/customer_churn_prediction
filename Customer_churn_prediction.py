# Creating a full, step-by-step Customer Churn prediction notebook implementation.
# LOCAL VERSION – compatible with VS Code, Jupyter, Colab
# -------------------------------------------------------

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, accuracy_score
)
import joblib
import os

RND = 42
np.random.seed(RND)

# 1) Generate synthetic Telco-like churn dataset
n = 5000
genders = np.random.choice(['Male','Female'], size=n, p=[0.51, 0.49])
senior = np.random.choice([0,1], size=n, p=[0.88, 0.12])
partner = np.random.choice(['Yes','No'], size=n, p=[0.45,0.55])
dependents = np.random.choice(['Yes','No'], size=n, p=[0.25,0.75])
tenure = np.random.exponential(scale=24, size=n).astype(int)
tenure = np.clip(tenure, 0, 72)
monthly_charges = np.round(np.random.normal(loc=70, scale=30, size=n),2)
monthly_charges = np.clip(monthly_charges, 18.0, 200.0)
total_charges = np.round(monthly_charges * tenure + np.random.normal(loc=20, scale=200, size=n),2)
total_charges = np.clip(total_charges, 0.0, None)

contract = np.random.choice(['Month-to-month','One year','Two year'], size=n, p=[0.55,0.25,0.20])
internet = np.random.choice(['DSL','Fiber optic','No'], size=n, p=[0.28,0.55,0.17])
payment = np.random.choice(['Electronic check','Mailed check','Bank transfer (automatic)','Credit card (automatic)'], size=n, p=[0.35,0.18,0.25,0.22])

# Churn probability
churn_prob = (
    0.25 * (contract == 'Month-to-month').astype(float) +
    0.15 * (payment == 'Electronic check').astype(float) +
    0.15 * (internet == 'Fiber optic').astype(float) +
    0.20 * (monthly_charges - monthly_charges.min())/(monthly_charges.max()-monthly_charges.min()) +
    0.20 * (1 - (tenure / (tenure.max()+1)))
)

churn_prob = np.clip(churn_prob + np.random.normal(0, 0.07, size=n), 0, 1)
churn = np.where(np.random.rand(n) < churn_prob, 'Yes', 'No')

df = pd.DataFrame({
    'gender': genders,
    'SeniorCitizen': senior,
    'Partner': partner,
    'Dependents': dependents,
    'tenure': tenure,
    'MonthlyCharges': monthly_charges,
    'TotalCharges': total_charges,
    'Contract': contract,
    'InternetService': internet,
    'PaymentMethod': payment,
    'Churn': churn
})

df['TotalCharges'] = df['TotalCharges'].round(2)

print("\n=== Sample Rows ===")
df.head(8)

# 2) Class distribution
print("\nClass distribution:\n", df['Churn'].value_counts().to_dict())

# 3) Basic EDA plots
plt.figure(figsize=(8,4))
df['Churn'].value_counts().plot(kind='bar')
plt.title('Churn counts')
plt.xlabel('Churn')
plt.ylabel('Count')
plt.show()

plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.hist(df['tenure'], bins=20)
plt.title('Tenure distribution')

plt.subplot(1,2,2)
plt.hist(df['MonthlyCharges'], bins=20)
plt.title('Monthly Charges distribution')
plt.show()

# 4) Preprocessing
target = 'Churn'
X = df.drop(columns=[target])
y = (df[target] == 'Yes').astype(int)

numeric_features = ['tenure','MonthlyCharges','TotalCharges','SeniorCitizen']
categorical_features = ['gender','Partner','Dependents','Contract','InternetService','PaymentMethod']

numeric_transformer = Pipeline(steps=[('scaler', StandardScaler())])
categorical_transformer = Pipeline(steps=[('onehot', OneHotEncoder(drop='first', sparse=False, handle_unknown='ignore'))])

preprocessor = ColumnTransformer([
    ('num', numeric_transformer, numeric_features),
    ('cat', categorical_transformer, categorical_features)
])

# 5) Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=RND, stratify=y
)

print(f"\nTrain shape: {X_train.shape}, Test shape: {X_test.shape}")

# 6) Build pipelines
models = {
    'LogisticRegression': LogisticRegression(max_iter=1000, random_state=RND),
    'RandomForest': RandomForestClassifier(n_estimators=200, random_state=RND),
    'GradientBoosting': GradientBoostingClassifier(n_estimators=200, random_state=RND)
}

pipelines = {
    name: Pipeline([('preprocessor', preprocessor), ('clf', model)])
    for name, model in models.items()
}

# 7) Train models
for name, pipe in pipelines.items():
    print(f"Training {name}...")
    pipe.fit(X_train, y_train)

# 8) Evaluate and plot ROC
results = []
plt.figure(figsize=(8,6))

for name, pipe in pipelines.items():
    y_pred = pipe.predict(X_test)
    y_score = pipe.predict_proba(X_test)[:,1]
    
    acc = accuracy_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_score)

    results.append((name, acc, roc))
    
    fpr, tpr, _ = roc_curve(y_test, y_score)
    plt.plot(fpr, tpr, label=f"{name} (AUC={roc:.3f})")

    print(f"\n=== {name} ===")
    print(f"Accuracy: {acc:.4f}, ROC-AUC: {roc:.4f}")
    print(classification_report(y_test, y_pred))

plt.plot([0,1],[0,1],'--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves')
plt.legend()
plt.show()

summary = pd.DataFrame(results, columns=['Model','Accuracy','ROC_AUC']).sort_values('ROC_AUC', ascending=False)
print("\n=== Model Summary ===")
summary

# 9) Best model
best_model_name = summary.iloc[0]['Model']
best_pipe = pipelines[best_model_name]

print("\nBest model:", best_model_name)

cm = confusion_matrix(y_test, best_pipe.predict(X_test))
print("\nConfusion Matrix:\n", cm)

plt.imshow(cm)
plt.title(f'Confusion Matrix ({best_model_name})')
plt.colorbar()
plt.show()

# 10) RandomForest Feature Importances
rf = pipelines['RandomForest']
ohe = rf.named_steps['preprocessor'].named_transformers_['cat'].named_steps['onehot']
cat_cols = ohe.get_feature_names_out(categorical_features)

feature_names = numeric_features + list(cat_cols)
importances = rf.named_steps['clf'].feature_importances_

feat_imp = pd.DataFrame({'feature': feature_names, 'importance': importances}) \
            .sort_values('importance', ascending=False).head(20)

print("\n=== Top 20 RF Features ===")
feat_imp

plt.barh(feat_imp['feature'][::-1], feat_imp['importance'][::-1])
plt.title('RandomForest Feature Importances')
plt.show()

# 11) Save best model
os.makedirs('churn_model', exist_ok=True)
model_path = 'churn_model/best_pipeline.joblib'
joblib.dump(best_pipe, model_path)
print("\nSaved best model to:", model_path)

# 12) Save Streamlit app code
streamlit_code = """
# Simple Streamlit app for Churn Prediction
import streamlit as st
import joblib
import pandas as pd

pipe = joblib.load('best_pipeline.joblib')

st.title('Customer Churn Prediction')

gender = st.selectbox('Gender', ['Male','Female'])
SeniorCitizen = st.selectbox('SeniorCitizen', [0,1])
Partner = st.selectbox('Partner', ['Yes','No'])
Dependents = st.selectbox('Dependents', ['Yes','No'])
tenure = st.number_input('Tenure (months)', min_value=0, max_value=100, value=12)
MonthlyCharges = st.number_input('Monthly charges', min_value=0.0, value=70.0)
TotalCharges = st.number_input('Total charges', min_value=0.0, value=1000.0)
Contract = st.selectbox('Contract', ['Month-to-month','One year','Two year'])
InternetService = st.selectbox('InternetService', ['DSL','Fiber optic','No'])
PaymentMethod = st.selectbox('PaymentMethod', ['Electronic check','Mailed check','Bank transfer (automatic)','Credit card (automatic)'])

if st.button('Predict'):
    df = pd.DataFrame([{
        'gender': gender,
        'SeniorCitizen': SeniorCitizen,
        'Partner': Partner,
        'Dependents': Dependents,
        'tenure': tenure,
        'MonthlyCharges': MonthlyCharges,
        'TotalCharges': TotalCharges,
        'Contract': Contract,
        'InternetService': InternetService,
        'PaymentMethod': PaymentMethod
    }])
    
    prob = pipe.predict_proba(df)[0][1]
    st.write("Churn Probability:", round(prob, 3))
"""

with open("churn_model/streamlit_app.py", "w") as f:
    f.write(streamlit_code)

print("\nStreamlit app saved to: churn_model/streamlit_app.py")

# 13) Save test predictions
test_out = X_test.copy()
test_out['true'] = y_test.values
test_out['pred'] = best_pipe.predict(X_test)
test_out['score'] = best_pipe.predict_proba(X_test)[:,1]

test_out.to_csv("churn_model/test_predictions.csv", index=False)
print("Saved test_predictions.csv")

print("\nEverything completed successfully!")
