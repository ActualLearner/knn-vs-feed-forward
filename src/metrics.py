"""Score predictions. The positive class is 1 = cancelled."""


def confusion_matrix(Y, Y_pred):
    true_positives = int(((Y_pred == 1) & (Y == 1)).sum())
    false_positives = int(((Y_pred == 1) & (Y == 0)).sum())
    false_negatives = int(((Y_pred == 0) & (Y == 1)).sum())
    true_negatives = int(((Y_pred == 0) & (Y == 0)).sum())
    return true_positives, false_positives, false_negatives, true_negatives


def compute_metrics(Y, Y_pred):
    true_positives, false_positives, false_negatives, true_negatives = confusion_matrix(Y, Y_pred)
    precision = true_positives / (true_positives + false_positives) if true_positives else 0.0
    recall = true_positives / (true_positives + false_negatives) if true_positives else 0.0
    f1 = 2 * precision * recall / (precision + recall) if true_positives else 0.0
    accuracy = (true_positives + true_negatives) / len(Y)
    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1}
