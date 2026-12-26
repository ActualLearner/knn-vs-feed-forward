"""K-nearest neighbours: similar bookings vote.

X_train: stored bookings, shape (m, n) = (number of bookings, number of features)
Y_train: their labels, shape (m,), 1 = cancelled and 0 = kept
"""
import numpy as np

from data import compute_class_weights


def euclidean(X_train, x):
    """Straight-line distance from one booking x to every stored booking."""
    return np.sqrt(np.sum((X_train - x) ** 2, axis=1))


def manhattan(X_train, x):
    """Sum of the absolute differences from one booking x to every stored booking."""
    return np.sum(np.abs(X_train - x), axis=1)


DISTANCES = {"euclidean": euclidean, "manhattan": manhattan}


def rank_neighbours(X_train, X, distance):
    """For each booking in X, list the stored bookings from nearest to farthest."""
    compute_distances = DISTANCES[distance]
    return [np.argsort(compute_distances(X_train, x), kind="stable") for x in X]


def vote(ranking, Y_train, k, balance_classes=True):
    """Let the k nearest bookings vote on each new booking."""
    class_weights = compute_class_weights(Y_train, balance_classes)
    Y_pred = []
    for neighbours in ranking:
        nearest = neighbours[:k]
        cancelled = np.sum(class_weights[nearest][Y_train[nearest] == 1])
        kept = np.sum(class_weights[nearest][Y_train[nearest] == 0])
        if cancelled == kept:
            Y_pred.append(Y_train[nearest[0]])  # tie: the nearest booking decides
        else:
            Y_pred.append(int(cancelled > kept))
    return np.array(Y_pred)


def predict(X_train, Y_train, X, k, distance, balance_classes=True):
    ranking = rank_neighbours(X_train, X, distance)
    return vote(ranking, Y_train, k, balance_classes)
