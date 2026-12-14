# Part A-1: Decision Tree classifier with pruning (Wine dataset)
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, accuracy_score

X, y = load_wine(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

for name, depth in [("Before pruning", None), ("After pruning (max_depth=3)", 3)]:
    model = DecisionTreeClassifier(max_depth=depth, random_state=42)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print(name)
    print("Confusion Matrix:\n", confusion_matrix(y_test, pred))
    print("Accuracy:", round(accuracy_score(y_test, pred), 4), "\n")

