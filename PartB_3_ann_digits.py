# Part B-3: Feedforward ANN for handwritten digit recognition using MNIST
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt
plt.switch_backend("Agg")        # save plot to file, no display needed

# 1. Load and preprocess MNIST
(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train, x_test = x_train / 255.0, x_test / 255.0   # normalize pixels 0-1
y_train, y_test = to_categorical(y_train, 10), to_categorical(y_test, 10)

# 2. Build feedforward ANN
model = Sequential()
model.add(Flatten(input_shape=(28, 28)))       # 28x28 image -> 784 vector
model.add(Dense(128, activation="relu"))       # hidden layer
model.add(Dense(64, activation="relu"))        # hidden layer
model.add(Dense(10, activation="softmax"))     # output: digits 0-9

# 3. Compile, train, evaluate
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
model.summary()
history = model.fit(x_train, y_train, epochs=5, batch_size=128,
                    validation_data=(x_test, y_test), verbose=2)
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\nTest Accuracy: {test_acc * 100:.2f}%")

# 4. Plot training accuracy
plt.plot(history.history["accuracy"], label="Train Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("Model Accuracy"); plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.legend()
plt.savefig("screenshots/PartB_3_accuracy.png")
print("Plot saved: screenshots/PartB_3_accuracy.png")

