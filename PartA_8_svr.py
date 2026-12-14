# Part A-8: Support Vector Regression with different kernels (Diabetes dataset)
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score

X, y = load_diabetes(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()        # SVR needs scaled features
X_train, X_test = scaler.fit_transform(X_train), scaler.transform(X_test)

for kernel in ["linear", "poly", "rbf"]:
    model = SVR(kernel=kernel)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    mse = mean_squared_error(y_test, pred)
    print("\nKernel:", kernel)
    print("MSE :", round(mse, 2))
    print("RMSE:", round(np.sqrt(mse), 2))
    print("R2  :", round(r2_score(y_test, pred), 4))

