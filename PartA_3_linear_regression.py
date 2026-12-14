# Part A-3: Linear Regression using Gradient Descent (Diabetes dataset)
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

data = load_diabetes()
X = data.data[:, 2]              # BMI feature
X = (X - X.mean()) / X.std()     # scale X, helps gradient descent
y = data.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

m, b, lr, n = 0, 0, 0.1, len(X_train)   # slope, intercept, learning rate
for _ in range(1000):                   # gradient descent
    error = y_train - (m * X_train + b)
    m += lr * (2 / n) * np.sum(X_train * error)
    b += lr * (2 / n) * np.sum(error)

pred = m * X_test + b
print("Slope:", round(m, 4))
print("Intercept:", round(b, 4))
print("MSE:", round(mean_squared_error(y_test, pred), 4))
print("R2 Score:", round(r2_score(y_test, pred), 4))

