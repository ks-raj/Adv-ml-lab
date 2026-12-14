# Part A-7: SVM with different kernels (Breast Cancer dataset)
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()        # SVM needs scaled features
X_train, X_test = scaler.fit_transform(X_train), scaler.transform(X_test)

for kernel in ["linear", "poly", "rbf"]:
    model = SVC(kernel=kernel)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print("\nKernel:", kernel)
    print("Accuracy:", round(accuracy_score(y_test, pred), 4))
    print("Confusion Matrix:\n", confusion_matrix(y_test, pred))

