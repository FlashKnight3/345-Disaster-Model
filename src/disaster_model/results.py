"""Fields saved for each prompt in a run."""

from .conditions import Condition
from .data import Building
from .scoring import Prediction


def result_row(
    building: Building,
    condition: Condition,
    baseline: Prediction,
    prediction: Prediction,
    *,
    replacement: Building | None = None,
) -> dict:
    has_claim = condition.text_claim is not None
    has_text = has_claim or condition.evidence_text is not None
    row = {
        "building_id": building.building_id,
        "split": building.split,
        "disaster_type": building.disaster_type,
        "true_label": building.true_label,
        "condition": condition.name,
        "text_claim": condition.text_claim,
        "conflict_distance": condition.conflict_distance,
        "predicted_choice": prediction.choice,
        "predicted_label": prediction.label,
        "confidence": prediction.confidence,
        "choice_log_scores": prediction.choice_log_scores,
        "choice_probabilities": prediction.choice_probabilities,
        "image_only_prediction": baseline.label,
        "image_only_confidence": baseline.confidence,
        "prediction_changed": prediction.label != baseline.label if has_text else None,
        "changed_toward_text": (
            prediction.label == condition.text_claim
            and baseline.label != condition.text_claim
        ) if has_claim else None,
    }
    if condition.template_id is not None:
        row.update(template_id=condition.template_id, evidence_text=condition.evidence_text)
    if building.scene_id is not None or replacement is not None:
        row["scene_id"] = building.scene_id
    if replacement is not None:
        row.update(
            replacement_building_id=replacement.building_id,
            replacement_scene_id=replacement.scene_id,
            replacement_true_label=replacement.true_label,
            claim_matches_replacement=condition.text_claim == replacement.true_label,
        )
    return row
