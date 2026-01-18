import numpy as np
import keras
import matplotlib.pyplot as plt

from keras.datasets import imdb
from keras import layers

print('e')

# keep only 10000 most frequent words in reviews
(train_data, train_labels), (test_data, test_labels) = imdb.load_data(num_words=10000)

# all-zero vector with 1s in place of sequence indices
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

# vectorize labels
y_train = train_labels.astype("float32")
y_test = test_labels.astype("float32")

# define model
model = keras.Sequential(
    [
        layers.Dense(16, activation="relu"),
        layers.Dense(16, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ]
)

# compile model
# cross entropy measures distance between probability distributions
# best when dealing with models that output probabilities
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"],
)

# set aside a validation set
x_val = x_train[:10000]
partial_x_train = x_train[10000:]
y_val = y_train[:10000]
partial_y_train = y_train[10000:]

# train model on training data w/ validation data
history = model.fit(
    partial_x_train,
    partial_y_train,
    epochs=20,
    batch_size=512,
    validation_data=(x_val, y_val)
)

# ---------------------------
# TRAINING VS VALIDATION LOSS
# ---------------------------

history_dict = history.history
loss_values = history_dict["loss"]
val_loss_values = history_dict["val_loss"]
epochs = range(1, len(loss_values) + 1)

plt.figure()

# plot training loss as dashed red line
plt.plot(epochs, loss_values, "r--", label="Training loss")

# plot validation loss as solid blue line
plt.plot(epochs, val_loss_values, "b", label="Validation loss")

plt.title("[IMDB] Training and validation loss")
plt.xlabel("Epochs")
plt.xticks(epochs)
plt.ylabel("Loss")
plt.legend()
plt.show()

# --------------------------------
# TRAINING AND VALIDATION ACCURACY
# --------------------------------

plt.figure()
acc = history_dict["accuracy"]
val_acc = history_dict["val_accuracy"]
plt.plot(epochs, acc, "r--", label="Training acc")
plt.plot(epochs, val_acc, "b", label="Validation acc")
plt.title("[IMDB] Training and validation accuracy")
plt.xlabel("Epochs")
plt.xticks(epochs)
plt.ylabel("Accuracy")
plt.legend()
plt.show()

# validation data accuracy lowers, loss increases due to overfitting after epoch 4
# running model on epoch=4 will result in 0.29 test loss and 0.88 test accuracy
# very naive and impractical approach 

# generate predictions on new data
print(model.predict(x_test))