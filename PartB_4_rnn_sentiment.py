# Part B-4: RNN/LSTM model for sentiment analysis using IMDB dataset
import numpy as np
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
plt.switch_backend("Agg")        # save plot to file, no display needed

# 1. Load IMDB dataset (top 10000 words)
vocab_size = 10000
(x_train, y_train), (x_test, y_test) = imdb.load_data(num_words=vocab_size)

# 2. Make all reviews same length
max_length = 200
x_train = pad_sequences(x_train, maxlen=max_length)
x_test = pad_sequences(x_test, maxlen=max_length)

# 3. Build LSTM model
model = Sequential()
model.add(Embedding(input_dim=vocab_size, output_dim=128, input_length=max_length))
model.add(LSTM(128, dropout=0.2, recurrent_dropout=0.2))
model.add(Dense(1, activation="sigmoid"))      # positive / negative

# 4. Compile and train
model.compile(loss="binary_crossentropy", optimizer=Adam(learning_rate=0.001),
              metrics=["accuracy"])
model.summary()
history = model.fit(x_train, y_train, epochs=3, batch_size=64,
                    validation_split=0.2, verbose=2)

# 5. Evaluate and predict one review
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\nTest Accuracy: {test_acc:.4f}")
prediction = model.predict(x_test[0].reshape(1, -1), verbose=0)
print("Predicted Sentiment:", "Positive" if prediction >= 0.5 else "Negative")

# 6. Plot training accuracy and loss
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Train Accuracy")
plt.plot(history.history["val_accuracy"], label="Val Accuracy")
plt.legend(); plt.title("Accuracy")
plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")
plt.legend(); plt.title("Loss")
plt.savefig("screenshots/PartB_4_accuracy_loss.png")
print("Plot saved: screenshots/PartB_4_accuracy_loss.png")

