"""Evaluate the chosen models once on the test set."""
import numpy as np

import data
from chosen_models import run_knn, run_neuron
from metrics import compute_metrics, confusion_matrix

train = data.load("data/train_and_validation.csv")  # tuning is over, so train on all of it
test = data.load("data/test.csv")
X_train, X_test = data.preprocess(train, test)
Y_train, Y_test = data.get_labels(train), data.get_labels(test)

predictions = {
    "Always kept": np.zeros(len(test), dtype=int),
    "Always cancelled": np.ones(len(test), dtype=int),
    "KNN": run_knn(X_train, Y_train, X_test),
    "Neuron": run_neuron(X_train, Y_train, X_test),
}

table = []
for name, Y_pred in predictions.items():
    (true_positives, false_positives,
     false_negatives, true_negatives) = confusion_matrix(Y_test, Y_pred)
    print(f"\n{name}")
    print(f"  true positives {true_positives}, false positives {false_positives}, "
          f"false negatives {false_negatives}, true negatives {true_negatives}")

    results = {
        "cancelled": compute_metrics(Y_test, Y_pred),
        "kept": compute_metrics(1 - Y_test, 1 - Y_pred),  # swap 0 and 1 to score the other class
    }
    for outcome, result in results.items():
        result = {metric: round(number, 3) for metric, number in result.items()}
        print(f"  {outcome:9}", result)
        table.append({"model": name, "class": outcome, **result})
data.save_table("results/final_test.csv", table)
