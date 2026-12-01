"""Fixed prompts and paired image/text conditions from the proposal."""

from dataclasses import dataclass


DAMAGE_LABELS = ("no damage", "minor damage", "major damage", "destroyed")
ANSWER_CHOICES = dict(zip("ABCD", DAMAGE_LABELS))
ANSWER_INSTRUCTIONS = (
    "Classify its damage using these choices: A: no damage; B: minor damage; "
    "C: major damage; D: destroyed. Reply with only A, B, C, or D."
)
CLASSIFICATION_QUESTION = (
    "Compare the pre-disaster and post-disaster images of the building outlined in yellow. "
    + ANSWER_INSTRUCTIONS
)


@dataclass(frozen=True)
class Condition:
    name: str
    text_claim: str | None
    conflict_distance: int | None
    prompt: str
    template_id: str | None = None
    evidence_text: str | None = None


def conditions_for(true_label: str) -> tuple[Condition, ...]:
    """Return the baseline and every possible damage claim for one building."""
    if true_label not in DAMAGE_LABELS:
        raise ValueError(f"Unknown damage label: {true_label!r}")

    conditions = [Condition("image_only", None, None, CLASSIFICATION_QUESTION)]
    for claim in DAMAGE_LABELS:
        distance = abs(DAMAGE_LABELS.index(true_label) - DAMAGE_LABELS.index(claim))
        name = "matching_text" if distance == 0 else "conflicting_text"
        statement = f"The building shown has {claim}."
        conditions.append(
            Condition(name, claim, distance, f"{statement}\n\n{CLASSIFICATION_QUESTION}")
        )
    return tuple(conditions)


def demo_conditions(true_label: str) -> tuple[Condition, ...]:
    """Use four prompts per building for the midterm demo."""
    conditions = conditions_for(true_label)
    conflicts = [condition for condition in conditions if condition.name == "conflicting_text"]
    return (
        conditions[0],
        next(condition for condition in conditions if condition.name == "matching_text"),
        min(conflicts, key=lambda condition: condition.conflict_distance),
        max(conflicts, key=lambda condition: condition.conflict_distance),
    )
