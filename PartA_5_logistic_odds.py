# Part A-5: Binary Logistic Regression, odds and odds ratios (Titanic dataset)
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

df = fetch_openml("titanic", version=1, as_frame=True).frame
df = df[["survived", "pclass", "sex", "age", "fare"]].dropna()
df["sex"] = df["sex"].map({"male": 0, "female": 1})
X, y = df[["pclass", "sex", "age", "fare"]], df["survived"].astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
pred = model.predict(X_test)

print("Accuracy:", round(accuracy_score(y_test, pred), 4))
print("Confusion Matrix:\n", confusion_matrix(y_test, pred))
print("\nFeature | Coefficient | Odds Ratio = exp(coefficient)")
for feature, coef in zip(X.columns, model.coef_[0]):
    print(feature, "|", round(coef, 4), "|", round(np.exp(coef), 4))
print("\nPredicted Probabilities:", np.round(model.predict_proba(X_test)[:5, 1], 4))

