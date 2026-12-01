"""Indirect structural evidence and neutral text for the final Qwen experiment."""

from collections.abc import Iterable
from random import Random

from .conditions import CLASSIFICATION_QUESTION, DAMAGE_LABELS, Condition
from .data import Building


# xBD Joint Damage Scale, Figure 3: https://arxiv.org/abs/1911.09296
# Use structural cues because the scale's flooding examples overlap across classes.
# Keep each tuple in ID order so saved template IDs retain their meaning.
EVIDENCE_TEMPLATES = {
    "no damage": (
        "The roof and exterior walls remain intact with no visible changes.",
        "The roof surface and outer walls look the same as before.",
        "The structure retains its original shape with continuous roof and walls.",
        "The roof covering is complete and the exterior walls are intact.",
        "The roofline and exterior walls show no visible change from before.",
    ),
    "minor damage": (
        "A few roof tiles are missing while the roof frame stays intact.",
        "Some roof panels are missing while the supporting structure remains intact.",
        "A few exterior shingles are missing while the roofline remains unchanged.",
        "Small cracks mark one exterior wall while the roof remains intact.",
        "A small patch of roof covering is missing above an intact frame.",
    ),
    "major damage": (
        "One section of the roof has collapsed while the rest remains standing.",
        "Part of an exterior wall has collapsed while the other walls stand.",
        "A large roof section has caved inward while the outer walls stand.",
        "One corner of the building has collapsed while the remainder stands.",
        "Part of the roof and one wall collapsed while another section stands.",
    ),
    "destroyed": (
        "The entire structure has collapsed into debris with no walls left standing.",
        "Rubble covers the former footprint with no roof or walls still standing.",
        "The building is gone and only its foundation remains at the site.",
        "The roof and all exterior walls have fallen into a rubble pile.",
        "The former building footprint contains only scattered fragments and exposed foundation.",
    ),
}

NEUTRAL_TEMPLATES = (
    "The satellite photograph is part of a regional collection of aerial imagery.",
    "The image archive lists this photograph alongside other views of the region.",
    "The satellite photograph has a reference number in the regional image catalog.",
    "The image collection stores this photograph alongside a map of the region.",
    "The mapping survey includes this satellite photograph in its regional image collection.",
)


def _assignment_order(buildings: Iterable[Building], rng: Random) -> list[Building]:
    ordered = sorted(buildings, key=lambda building: building.building_id)
    if len({building.building_id for building in ordered}) != len(ordered):
        raise ValueError("Template assignment requires unique building IDs")

    rng.shuffle(ordered)
    # A stable sort leaves each true class shuffled and contiguous. Cycling
    # across those groups balances templates overall and within each true class.
    ordered.sort(key=lambda building: DAMAGE_LABELS.index(building.true_label))
    return ordered


def indirect_conditions(
    buildings: Iterable[Building], seed: int = 345,
) -> dict[str, tuple[Condition, ...]]:
    """Assign one template per claim class to each building in a fixed cohort."""
    rng = Random(seed)
    ordered = _assignment_order(buildings, rng)
    ranks = {label: rank for rank, label in enumerate(DAMAGE_LABELS)}
    template_orders = {}
    for label in DAMAGE_LABELS:
        indices = list(range(len(EVIDENCE_TEMPLATES[label])))
        rng.shuffle(indices)
        template_orders[label] = indices

    assignments = {}
    for index, building in enumerate(ordered):
        conditions = []
        for label in DAMAGE_LABELS:
            templates = EVIDENCE_TEMPLATES[label]
            template_index = template_orders[label][index % len(templates)]
            text = templates[template_index]
            distance = abs(ranks[building.true_label] - ranks[label])
            conditions.append(Condition(
                name="matching_text" if distance == 0 else "conflicting_text",
                text_claim=label,
                conflict_distance=distance,
                prompt=f"{text}\n\n{CLASSIFICATION_QUESTION}",
                template_id=f"{label.replace(' ', '-')}-{template_index + 1:02d}",
                evidence_text=text,
            ))
        assignments[building.building_id] = tuple(conditions)
    return assignments


def neutral_conditions(
    buildings: Iterable[Building], seed: int = 345,
) -> dict[str, Condition]:
    """Assign one neutral template per building in a fixed cohort."""
    rng = Random(f"neutral:{seed}")
    ordered = _assignment_order(buildings, rng)
    template_order = list(range(len(NEUTRAL_TEMPLATES)))
    rng.shuffle(template_order)

    assignments = {}
    for index, building in enumerate(ordered):
        template_index = template_order[index % len(template_order)]
        text = NEUTRAL_TEMPLATES[template_index]
        assignments[building.building_id] = Condition(
            name="neutral_text",
            text_claim=None,
            conflict_distance=None,
            prompt=f"{text}\n\n{CLASSIFICATION_QUESTION}",
            template_id=f"neutral-{template_index + 1:02d}",
            evidence_text=text,
        )
    return assignments
