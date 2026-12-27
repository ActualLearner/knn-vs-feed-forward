"""A single neuron, trained with gradient descent.

X: bookings, shape (m, n) = (number of bookings, number of features)
Y: labels, shape (m,), 1 = cancelled and 0 = kept
w: weights, shape (n,)
b: bias, one number
"""
import numpy as np

from activations import ACTIVATIONS
from data import compute_class_weights


def initialize_parameters(n):
    """Small random weights. At exactly 0, ReLU would have a derivative of 0 and never learn."""
    w = np.random.default_rng(0).normal(0, 0.01, n)
    b = 0.0
    return w, b


def make_targets(Y, activation):
    """Turn 0 and 1 into the outputs this activation should aim for."""
    _, _, kept, cancelled = ACTIVATIONS[activation]
    return np.where(Y == 1, cancelled, kept)


def forward_propagation(X, w, b, activation):
    """Return the scores Z and the outputs A."""
    g = ACTIVATIONS[activation][0]
    Z = np.dot(X, w) + b
    A = g(Z)
    return Z, A


def compute_cost(A, T, class_weights):
    """Average squared error against the targets T. class_weights = one weight per booking."""
    m = len(T)
    return np.sum(class_weights * (A - T) ** 2) / (2 * m)


def backward_propagation(X, Z, A, T, class_weights, activation):
    """Return dw and db: how the cost changes when w and b change."""
    m = len(T)
    g_derivative = ACTIVATIONS[activation][1]
    dZ = class_weights * (A - T) * g_derivative(Z)
    dw = np.dot(X.T, dZ) / m
    db = np.sum(dZ) / m
    return dw, db


def update_parameters(w, b, dw, db, learning_rate):
    w = w - learning_rate * dw
    b = b - learning_rate * db
    return w, b


def train(X, Y, activation, learning_rate, epochs, balance_classes=True,
          print_cost=False):
    w, b = initialize_parameters(X.shape[1])
    T = make_targets(Y, activation)
    class_weights = compute_class_weights(Y, balance_classes)

    for i in range(epochs):
        Z, A = forward_propagation(X, w, b, activation)
        if print_cost and i % 100 == 0:
            print(f"  after {i:3} epochs: {compute_cost(A, T, class_weights):.3f}")
        dw, db = backward_propagation(X, Z, A, T, class_weights, activation)
        w, b = update_parameters(w, b, dw, db, learning_rate)
    return w, b


def predict(X, w, b, activation):
    """Cancelled if the output is at least halfway between the two targets."""
    _, _, kept, cancelled = ACTIVATIONS[activation]
    threshold = (kept + cancelled) / 2
    _, A = forward_propagation(X, w, b, activation)
    return (A >= threshold).astype(int)
