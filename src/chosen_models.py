"""The best settings found by the two tuning scripts, and one way to run each model."""
import knn
import neuron

KNN_SETTINGS = {"k": 21, "distance": "euclidean"}
NEURON_SETTINGS = {"activation": "softsign", "learning_rate": 0.1, "epochs": 1000}


def run_knn(X_train, Y_train, X, balance_classes=True):
    return knn.predict(X_train, Y_train, X, **KNN_SETTINGS, balance_classes=balance_classes)


def run_neuron(X_train, Y_train, X, balance_classes=True):
    w, b = neuron.train(X_train, Y_train, **NEURON_SETTINGS, balance_classes=balance_classes)
    return neuron.predict(X, w, b, NEURON_SETTINGS["activation"])
