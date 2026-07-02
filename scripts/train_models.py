import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import numpy as np

df = pd.read_csv(r"C:\Users\Hrithik Rai\Downloads\Protein_Toxicity_Project\features.csv")

X = df.drop("Label", axis=1)
y = df["Label"]

# Pipelines — scaler + model together
models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000, C=1.0))
    ]),
    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(kernel="rbf", C=1.0, gamma="scale"))
    ]),
    "Random Forest": Pipeline([
        ("scaler", StandardScaler()),
        ("model", RandomForestClassifier(n_estimators=200, random_state=42))
    ])
}

# 10-fold cross validation
cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

print("--- 10-Fold Cross Validation Results ---\n")
for name, pipeline in models.items():
    scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy")
    print(f"{name}")
    print(f"  Fold Accuracies : {[round(s, 2) for s in scores]}")
    print(f"  Mean Accuracy   : {scores.mean():.4f}")
    print(f"  Std Deviation   : {scores.std():.4f}\n")