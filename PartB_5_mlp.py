# Part B-5: MLP (backpropagation), effect of learning rate and hidden size (Iris)
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train, X_test = scaler.fit_transform(X_train), scaler.transform(X_test)

print("Learning Rate | Hidden Neurons | Accuracy")
for lr in [0.001, 0.01, 0.1]:
    for neurons in [5, 10, 20]:
        model = MLPClassifier(hidden_layer_sizes=(neurons,), learning_rate_init=lr,
                              solver="sgd", max_iter=2000, random_state=42)
        model.fit(X_train, y_train)      # training = backpropagation
        acc = accuracy_score(y_test, model.predict(X_test))
        print(lr, "|", neurons, "|", round(acc, 4))

