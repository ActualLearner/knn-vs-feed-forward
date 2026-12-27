"""Ablation study: leave out one preprocessing step at a time and compare the scores."""
import numpy as np

import data
from chosen_models import run_knn, run_neuron
from metrics import compute_metrics

np.seterr(over="ignore", invalid="ignore")  # training can diverge without z-score

MODELS = {"KNN": run_knn, "Neuron": run_neuron}
VERSIONS = {
    "full preprocessing": {},
    "without standardization": {"scale": False},
    "without grouping rare values": {"group_rare": False},
    "without class balancing": {"balance_classes": False},
}
SPLITS = 5  # average over 5 random splits, because a single split can be unusually easy or hard


def average_scores(model, scale=True, group_rare=True, balance_classes=True):
    f1, recall = [], []
    for seed in range(SPLITS):
        train, validation = data.stratified_split(bookings, seed)
        X_train, X_val = data.preprocess(train, validation, scale, group_rare)
        Y_pred = model(X_train, data.get_labels(train), X_val, balance_classes)
        result = compute_metrics(data.get_labels(validation), Y_pred)
        f1.append(result["f1"])
        recall.append(result["recall"])
    return np.mean(f1), min(f1), max(f1), np.mean(recall)


bookings = data.load("data/train_and_validation.csv")

table = []
for model_name, model in MODELS.items():
    print(f"\n{model_name}")
    for version, disabled_step in VERSIONS.items():
        f1, lowest, highest, recall = average_scores(model, **disabled_step)
        print(f"  {version:28} F1 {f1:.2f} ({lowest:.2f} to {highest:.2f})  recall {recall:.2f}")
        table.append({"model": model_name, "version": version, "f1": round(f1, 3),
                      "lowest_f1": round(lowest, 3), "highest_f1": round(highest, 3),
                      "recall": round(recall, 3)})
data.save_table("results/ablation_study.csv", table)
