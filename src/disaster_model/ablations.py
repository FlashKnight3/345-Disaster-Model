"""Paired text-only and mismatched-image controls for indirect evidence."""

from collections.abc import Iterable
from dataclasses import replace
from random import Random

from .conditions import ANSWER_INSTRUCTIONS, Condition
from .data import Building


def visual_ablations(condition: Condition) -> tuple[Condition, Condition]:
    """Keep the original evidence and return text-only and replacement conditions."""
    if condition.evidence_text is None or condition.text_claim is None:
        raise ValueError("Visual ablations require an indirect damage claim")
    return (
        replace(
            condition,
            name="text_only",
            prompt=(
                f"{condition.evidence_text}\n\n"
                "Use the description above to assess the building. " + ANSWER_INSTRUCTIONS
            ),
        ),
        replace(condition, name="mismatched_images"),
    )


def replacement_buildings(
    buildings: Iterable[Building], seed: int = 345,
) -> dict[str, Building]:
    """Select one different-class image pair per building from the same split."""
    ordered = sorted(buildings, key=lambda building: building.building_id)
    if len({building.building_id for building in ordered}) != len(ordered):
        raise ValueError("Replacement selection requires unique building IDs")

    rng = Random(f"replacement:{seed}")
    replacements = {}
    for building in ordered:
        eligible = [other for other in ordered
                    if other.split == building.split and other.true_label != building.true_label]
        if not eligible:
            raise ValueError(f"No different-class replacement in split {building.split!r} "
                             f"for {building.building_id}")
        other_scenes = [
            other for other in eligible
            if building.scene_id and other.scene_id and other.scene_id != building.scene_id
        ]
        replacements[building.building_id] = rng.choice(other_scenes or eligible)
    return replacements
