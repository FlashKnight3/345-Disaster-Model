"""Four-class metrics shared by specialist training, evaluation, and reporting."""

from .conditions import DAMAGE_LABELS


def classification_metrics(true_indices: list[int], predicted_indices: list[int]) -> dict:
    if len(true_indices) != len(predicted_indices) or not true_indices:
        raise ValueError("Expected equally sized, nonempty true and predicted labels")
    size = len(DAMAGE_LABELS)
    matrix = [[0] * size for _ in range(size)]
    for truth, prediction in zip(true_indices, predicted_indices):
        if not (0 <= truth < size and 0 <= prediction < size):
            raise ValueError("Class index out of range")
        matrix[truth][prediction] += 1
    per_class = {}
    for index, label in enumerate(DAMAGE_LABELS):
        tp = matrix[index][index]
        support = sum(matrix[index])
        predicted_count = sum(matrix[row][index] for row in range(size))
        precision = tp / predicted_count if predicted_count else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {
            "precision": precision, "recall": recall, "f1": f1, "support": support,
        }
    return {
        "n": len(true_indices),
        "accuracy": sum(matrix[i][i] for i in range(size)) / len(true_indices),
        "macro_f1": sum(per_class[label]["f1"] for label in DAMAGE_LABELS) / size,
        "per_class": per_class,
        "confusion_matrix": matrix,
        "label_order": list(DAMAGE_LABELS),
    }
