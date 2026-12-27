"""Seven activation functions and their derivatives. Z is the neuron's score."""
import numpy as np


def step(Z):
    return np.where(Z >= 0, 1.0, 0.0)


def step_derivative(Z):
    return np.ones_like(Z)  # perceptron rule: the real derivative is 0, so it would never learn


def linear(Z):
    return Z


def linear_derivative(Z):
    return np.ones_like(Z)


def sigmoid(Z):
    return 1 / (1 + np.exp(-np.clip(Z, -500, 500)))


def sigmoid_derivative(Z):
    A = sigmoid(Z)
    return A * (1 - A)


def tanh(Z):
    return np.tanh(Z)


def tanh_derivative(Z):
    return 1 - np.tanh(Z) ** 2


def relu(Z):
    return np.maximum(0, Z)


def relu_derivative(Z):
    return np.where(Z > 0, 1.0, 0.0)


def leaky_relu(Z):
    return np.where(Z > 0, Z, 0.1 * Z)


def leaky_relu_derivative(Z):
    return np.where(Z > 0, 1.0, 0.1)


def softsign(Z):
    return Z / (1 + np.abs(Z))


def softsign_derivative(Z):
    return 1 / (1 + np.abs(Z)) ** 2


# name: (function, derivative, output we want for kept, output we want for cancelled)
ACTIVATIONS = {
    "step": (step, step_derivative, 0, 1),
    "linear": (linear, linear_derivative, -1, 1),
    "sigmoid": (sigmoid, sigmoid_derivative, 0, 1),
    "tanh": (tanh, tanh_derivative, -1, 1),
    "relu": (relu, relu_derivative, 0, 1),
    "leaky relu": (leaky_relu, leaky_relu_derivative, 0, 1),
    "softsign": (softsign, softsign_derivative, -1, 1),
}
