"""Error analysis on the validation set, so the test set stays unused."""
import numpy as np

import data
import knn
from chosen_models import KNN_SETTINGS, run_knn, run_neuron

train, validation = data.stratified_split(data.load("data/train_and_validation.csv"), seed=0)
X_train, X_val = data.preprocess(train, validation)
Y_train, Y_val = data.get_labels(train), data.get_labels(validation)

lead_time = np.array([float(b["lead_time"]) for b in validation])
price = np.array([float(b["adr"]) for b in validation])
online = np.array([b["market_segment"] == "Online TA" for b in validation])
ranking = knn.rank_neighbours(X_train, X_val, KNN_SETTINGS["distance"])
neighbour_cancel_rate = np.array([Y_train[neighbours[:KNN_SETTINGS["k"]]].mean()
                                  for neighbours in ranking])


def print_error_groups(name, Y_pred):
    """Print the average booking in each group."""
    groups = {
        "true positives": (Y_pred == 1) & (Y_val == 1),
        "false positives": (Y_pred == 1) & (Y_val == 0),
        "false negatives": (Y_pred == 0) & (Y_val == 1),
        "true negatives": (Y_pred == 0) & (Y_val == 0),
    }
    print(f"\n{name:15}  bookings   lead time  price  online  similar bookings cancelled")
    for group, rows in groups.items():
        print(f"{group:15}  {rows.sum():8}  {lead_time[rows].mean():10.0f}  "
              f"{price[rows].mean():5.0f}  {online[rows].mean():6.0%}  "
              f"{neighbour_cancel_rate[rows].mean():26.0%}")


knn_pred = run_knn(X_train, Y_train, X_val)
neuron_pred = run_neuron(X_train, Y_train, X_val)
print_error_groups("KNN", knn_pred)
print_error_groups("Neuron", neuron_pred)

knn_wrong, neuron_wrong = knn_pred != Y_val, neuron_pred != Y_val
print("\nBoth models wrong:", (knn_wrong & neuron_wrong).sum())
print("Only KNN wrong:", (knn_wrong & ~neuron_wrong).sum())
print("Only the neuron wrong:", (neuron_wrong & ~knn_wrong).sum())
