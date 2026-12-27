"""Test that backward_propagation is correct.

Nudge each parameter up and down a little, measure how the cost really changes,
and compare that with the gradient we calculate.
"""
import numpy as np

import data
from activations import ACTIVATIONS
from neuron import (backward_propagation, compute_cost, forward_propagation,
                    initialize_parameters, make_targets)

EPSILON = 1e-6
TOLERANCE = 1e-7


def gradient_check(X, Y, activation):
    """Return the relative difference between our gradient and the measured one."""
    w, b = initialize_parameters(X.shape[1])
    T = make_targets(Y, activation)
    class_weights = data.compute_class_weights(Y, balance_classes=True)

    Z, A = forward_propagation(X, w, b, activation)
    dw, db = backward_propagation(X, Z, A, T, class_weights, activation)
    grad = np.append(dw, db)

    def cost(theta):
        _, A = forward_propagation(X, theta[:-1], theta[-1], activation)
        return compute_cost(A, T, class_weights)

    theta = np.append(w, b)  # all parameters in one list
    grad_approx = np.zeros(len(theta))
    for i in range(len(theta)):
        theta_plus, theta_minus = theta.copy(), theta.copy()
        theta_plus[i] += EPSILON
        theta_minus[i] -= EPSILON
        grad_approx[i] = (cost(theta_plus) - cost(theta_minus)) / (2 * EPSILON)

    return (np.linalg.norm(grad - grad_approx)
            / (np.linalg.norm(grad) + np.linalg.norm(grad_approx)))


bookings, _ = data.stratified_split(data.load("data/train_and_validation.csv"), seed=0)
X, _ = data.preprocess(bookings, bookings)
Y = data.get_labels(bookings)

for activation in ACTIVATIONS:
    if activation == "step":
        print("step        skipped: its real derivative is 0, so it uses the perceptron rule")
        continue
    difference = gradient_check(X, Y, activation)
    result = "correct" if difference < TOLERANCE else "WRONG"
    print(f"{activation:11} {result}  (difference {difference:.0e})")
