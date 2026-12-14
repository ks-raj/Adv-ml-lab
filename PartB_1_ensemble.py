# Part B-1: Ensemble learning - Random Forest vs Gradient Boosting (Iris)
import numpy as np
import matplotlib.pyplot as plt
plt.switch_backend("Agg")        # save plot to file, no display needed
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns

data = load_iris()
X, y = data.data, data.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train, y_train)
gb = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1,
                                random_state=42).fit(X_train, y_train)
rf_pred, gb_pred = rf.predict(X_test), gb.predict(X_test)

print("Random Forest Accuracy:", round(accuracy_score(y_test, rf_pred), 4))
print("Gradient Boosting Accuracy:", round(accuracy_score(y_test, gb_pred), 4))
print("\nRandom Forest Classification Report:\n", classification_report(y_test, rf_pred))
print("Gradient Boosting Classification Report:\n", classification_report(y_test, gb_pred))

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
sns.heatmap(confusion_matrix(y_test, rf_pred), annot=True, fmt="d", cmap="Blues")
plt.title("Random Forest Confusion Matrix"); plt.xlabel("Predicted"); plt.ylabel("Actual")
plt.subplot(1, 2, 2)
sns.heatmap(confusion_matrix(y_test, gb_pred), annot=True, fmt="d", cmap="Greens")
plt.title("Gradient Boosting Confusion Matrix"); plt.xlabel("Predicted"); plt.ylabel("Actual")
plt.tight_layout(); plt.savefig("screenshots/PartB_1_confusion_matrix.png")

plt.figure(figsize=(10, 4))
indices = np.arange(X.shape[1])
plt.bar(indices - 0.15, rf.feature_importances_, 0.3, label="Random Forest")
plt.bar(indices + 0.15, gb.feature_importances_, 0.3, label="Gradient Boosting")
plt.xticks(indices, data.feature_names, rotation=45)
plt.ylabel("Feature Importance"); plt.title("Feature Importance Comparison"); plt.legend()
plt.tight_layout(); plt.savefig("screenshots/PartB_1_feature_importance.png")
print("Plots saved in screenshots folder")

