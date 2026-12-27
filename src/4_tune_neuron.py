"""Choose the neuron's activation, learning rate and number of epochs."""
import numpy as np

import data
import neuron
from activations import ACTIVATIONS
from metrics import compute_metrics

np.seterr(over="ignore", invalid="ignore")  # training can diverge if the learning rate is too high

train, validation = data.stratified_split(data.load("data/train_and_validation.csv"), seed=0)
X_train, X_val = data.preprocess(train, validation)
Y_train, Y_val = data.get_labels(train), data.get_labels(validation)

print("Best result for each activation:")
table = []
for activation in ACTIVATIONS:
    results = []
    for learning_rate in [0.01, 0.1, 0.3, 1.0]:
        for epochs in [100, 500, 1000]:
            w, b = neuron.train(X_train, Y_train, activation, learning_rate, epochs)
            train_f1 = compute_metrics(Y_train, neuron.predict(X_train, w, b, activation))["f1"]
            val_f1 = compute_metrics(Y_val, neuron.predict(X_val, w, b, activation))["f1"]
            results.append({"activation": activation, "learning_rate": learning_rate,
                            "epochs": epochs, "train_f1": round(train_f1, 3),
                            "val_f1": round(val_f1, 3)})
    best = max(results, key=lambda result: result["val_f1"])
    print(f"  {activation:11} training F1 {best['train_f1']:.3f}  "
          f"validation F1 {best['val_f1']:.3f}  "
          f"(learning rate {best['learning_rate']}, {best['epochs']} epochs)")
    table += results
data.save_table("results/tuning_neuron.csv", table)
