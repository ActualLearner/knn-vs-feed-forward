"""Choose K and the distance: try every pair and keep the best F1 on validation."""
import data
import knn
from metrics import compute_metrics

K_VALUES = [1, 3, 5, 9, 15, 21, 31, 41, 51, 101]

train, validation = data.stratified_split(data.load("data/train_and_validation.csv"), seed=0)
X_train, X_val = data.preprocess(train, validation)
Y_train, Y_val = data.get_labels(train), data.get_labels(validation)

table = []
for distance in knn.DISTANCES:
    train_ranking = knn.rank_neighbours(X_train, X_train, distance)
    val_ranking = knn.rank_neighbours(X_train, X_val, distance)

    print(f"\n{distance}\n  K  training F1  validation F1")
    rows = []
    for k in K_VALUES:
        train_f1 = compute_metrics(Y_train, knn.vote(train_ranking, Y_train, k))["f1"]
        val_f1 = compute_metrics(Y_val, knn.vote(val_ranking, Y_train, k))["f1"]
        rows.append({"distance": distance, "k": k,
                     "train_f1": round(train_f1, 3), "val_f1": round(val_f1, 3)})
        print(f"{k:3}  {train_f1:11.3f}  {val_f1:13.3f}")

    best = max(rows, key=lambda row: row["val_f1"])
    print(f"Best: K = {best['k']}")
    table += rows
data.save_table("results/tuning_knn.csv", table)
