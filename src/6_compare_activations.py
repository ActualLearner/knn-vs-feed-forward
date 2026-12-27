"""Compare the decisions of all seven activations when they share the same weights."""
import numpy as np

import data
import neuron
from activations import ACTIVATIONS
from chosen_models import NEURON_SETTINGS

print("The same three scores through each activation:")
for name, (g, *_) in ACTIVATIONS.items():
    low, middle, high = g(np.array([-2.0, 0.0, 2.0]))
    print(f"  {name:11} -2 -> {low:5.2f}    0 -> {middle:5.2f}    2 -> {high:5.2f}")

bookings = data.load("data/train_and_validation.csv")
train, validation = data.stratified_split(bookings, seed=0)
X_train, X_val = data.preprocess(train, validation)
print("\nTraining cost of the chosen neuron:")
w, b = neuron.train(X_train, data.get_labels(train), **NEURON_SETTINGS, print_cost=True)

Z = np.dot(X_val, w) + b
cancelled_by_score = Z >= 0

print("\nSame weights, cancelled if output >= activation(0):")
for name, (g, *_) in ACTIVATIONS.items():
    cancelled = g(Z) >= g(np.array(0.0))
    different = (cancelled != cancelled_by_score).sum()
    print(f"  {name:11} {different} of {len(Z)} decisions differ from 'score >= 0'")

print("\nReLU turns every negative score into 0, so 'output >= 0' is always true.")
cancelled = ACTIVATIONS["relu"][0](Z) > 0
print("With 'output > 0' instead:", (cancelled != cancelled_by_score).sum(), "decisions differ")
