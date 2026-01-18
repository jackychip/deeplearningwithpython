import keras
import numpy as np
import matplotlib.pyplot as plt

from keras.datasets import california_housing
from keras import layers

(train_data, train_targets), (test_data, test_targets) = california_housing.load_data(version="small")

# feature-wise normalization: center each feature around 0 with a unit of st. dev margin
# NOTE: quantities used for normalization should only be computed with training data
mean = train_data.mean(axis=0)
std = train_data.std(axis=0)
x_train = (train_data - mean) / std
x_test = (test_data - mean) / std

# scaling targets
y_train = train_targets / 100000
y_test = test_targets / 100000

# less training data = worse overfitting
# using a small model is one way to mitigate overfitting

def get_model():
    # we need to instantiate the same model multiple times, so you use a function
    # no activation for final layer as to not contrain range of output
    # common in scalar regression models (prediction of a single continuous value)
    model = keras.Sequential(
        [
            layers.Dense(64, activation="relu"),
            layers.Dense(64, activation="relu"),
            layers.Dense(1),
        ]
    )
    
    model.compile(
        optimizer="adam",
        loss="mean_squared_error", # common for regression problemss
        metrics=["mean_absolute_error"], # abs diff between predictions and targets
    )

    return model

# k-fold cross validation: splitting the dataset into K partitions, and running validation
# on each partition (rest training). 
# the validation score is the average of the K validation scores
k = 4
num_val_samples = len(x_train) // k
num_epochs = 200
all_mae_histories = []
# all_scores = []

for i in range(k):
    print(f"Processing fold #{i + 1}")

    # prepare validation data (data from partition #k)
    fold_x_val = x_train[i * num_val_samples : (i + 1) * num_val_samples]
    fold_y_val = y_train[i * num_val_samples : (i + 1) * num_val_samples]

    # prepare training data (data from all other partitions)
    fold_x_train = np.concatenate(
        [x_train[: i * num_val_samples], x_train[(i + 1) * num_val_samples :]],
        axis = 0
    )

    fold_y_train = np.concatenate(
        [y_train[: i * num_val_samples], y_train[(i + 1) * num_val_samples :]],
        axis = 0
    )

    # build keras model (already compiled)
    model = get_model()

    # train model
    history = model.fit(
        fold_x_train,
        fold_y_train,
        validation_data=(fold_x_val, fold_y_val),
        epochs=num_epochs,
        batch_size=16,
        verbose=0,
    )

    mae_history = history.history["val_mean_absolute_error"]
    all_mae_histories.append(mae_history)

    # evaluates model on validation data
    # scores = model.evaluate(fold_x_val, fold_y_val, verbose=0)
    # val_loss, val_mae = scores
    # all_scores.append(val_mae)

average_mae_history = [
    np.mean([x[i] for x in all_mae_histories]) for i in range(num_epochs)
]

truncated_mae_history = average_mae_history[10:]
epochs = range(10, len(truncated_mae_history) + 10)
plt.plot(epochs, truncated_mae_history)
plt.xlabel("Epochs")
plt.ylabel("Validation MAE")
plt.show()

predictions = model.predict(x_test)
print(predictions[0])