import numpy as np
import keras
import matplotlib.pyplot as plt

from keras import layers
from keras.datasets import reuters
from keras.utils import to_categorical

(train_data, train_labels), (test_data, test_labels) = reuters.load_data(num_words=10000)

def multi_hot_encode(sequences, num_classes):
    # create zeroed matrix of shape (len(sequences), num_classes)
    results = np.zeros((len(sequences), num_classes))

    for i, sequence in enumerate(sequences):
        # set specific indicies of results[i] to 1s
        results[i][sequence] = 1.0
    
    return results

# vectorized training data
x_train = multi_hot_encode(train_data, num_classes=10000)

# vectorized test data
x_test = multi_hot_encode(test_data, num_classes=10000)

# vectorize label data
# one hot encoding AKA categorical encoding
# all-zero vector with a 1 in place of the label index
y_train = to_categorical(train_labels)
y_test = to_categorical(test_labels)

# 46 different classes requires larger intermediate layers
# ends the model with layer of size 46 for each output class
# softmax: probability distribution over 46 different output classes (sums to 1)
model = keras.Sequential(
    [
        layers.Dense(64, activation="relu"),
        layers.Dense(64, activation="relu"),
        layers.Dense(46, activation="softmax"),
    ]
)

# categorical cross entropy measures distance between two prob. distributions
# model output vs. true distribution of labels
# top-k accuracy > accuracy (correct classs as second choice yields accuracy of 0)
top_3_accuracy = keras.metrics.TopKCategoricalAccuracy(
    k=3, name="top_3_accuracy"
)

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy", top_3_accuracy],
)

# validation data
x_val = x_train[:1000]
partial_x_train = x_train[1000:]
y_val = y_train[:1000]
partial_y_train = y_train[1000:]

# train model
history = model.fit(
    partial_x_train,
    partial_y_train,
    epochs=20,
    batch_size=512,
    validation_data=(x_val, y_val),
)

# ---------------------------
# TRAINING VS VALIDATION LOSS
# ---------------------------

plt.figure()
loss = history.history["loss"]
val_loss = history.history["val_loss"]
epochs = range(1, len(loss) + 1)
plt.plot(epochs, loss, "r--", label="Training loss")
plt.plot(epochs, val_loss, "b", label="Validation loss")
plt.title("Training and validation loss")
plt.xlabel("Epochs")
plt.xticks(epochs)
plt.ylabel("Loss")
plt.legend()
plt.show()

# --------------------------------
# TRAINING AND VALIDATION ACCURACY
# --------------------------------

plt.figure()
acc = history.history["accuracy"]
val_acc = history.history["val_accuracy"]
plt.plot(epochs, acc, "r--", label="Training accuracy")
plt.plot(epochs, val_acc, "b", label="Validation accuracy")
plt.title("Training and validation accuracy")
plt.xlabel("Epochs")
plt.xticks(epochs)
plt.ylabel("Accuracy")
plt.legend()
plt.show()

# --------------------------------------
# TRAINING AND VALIDATION TOP-3 ACCURACY
# --------------------------------------

plt.figure()
acc = history.history["top_3_accuracy"]
val_acc = history.history["val_top_3_accuracy"]
plt.plot(epochs, acc, "r--", label="Training top-3 accuracy")
plt.plot(epochs, val_acc, "b", label="Validation top-3 accuracy")
plt.title("Training and validation top-3 accuracy")
plt.xlabel("Epochs")
plt.xticks(epochs)
plt.ylabel("Top-3 accuracy")
plt.legend()
plt.show()

# model begins to overfit @ around epoch 9

predictions = model.predict(x_test)

# each entry in predictions is a vector of length 46
print(predictions[0].shape)

# class with the highest probability
print(np.argmax(predictions[0]))