"""Verify pairing, result metadata, and text-only caching without model weights."""

from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock

from disaster_model.ablations import replacement_buildings, visual_ablations
from disaster_model.conditions import ANSWER_INSTRUCTIONS
from disaster_model.data import Building
from disaster_model.evidence import indirect_conditions
from disaster_model.qwen import QwenChoiceScorer
from disaster_model.results import result_row
from disaster_model.scoring import prediction_from_scores


class VisualAblationsTest(TestCase):
    def test_replacement_prefers_different_scene_and_keeps_original_target(self):
        def building(identifier, label, scene, split="test"):
            return Building(identifier, Path("pre"), Path("post"), label, split, scene_id=scene)

        original = building("target", "minor damage", "scene-a")
        same_scene = building("same-scene", "major damage", "scene-a")
        replacement = building("replacement", "destroyed", "scene-b")
        same_class = building("same-class", "minor damage", "scene-c")
        training = building("training", "destroyed", "scene-d", "train")
        training_peer = building("training-peer", "no damage", "scene-e", "train")
        cohort = [original, same_scene, replacement, same_class, training, training_peer]

        selected = replacement_buildings(cohort)
        self.assertEqual(selected, replacement_buildings(reversed(cohort)))
        self.assertEqual(selected[original.building_id], replacement)
        self.assertEqual(replacement_buildings([original, same_scene])[original.building_id], same_scene)
        with self.assertRaisesRegex(ValueError, "No different-class replacement"):
            replacement_buildings([original, training])

        prediction = prediction_from_scores(dict(A=0, B=1, C=0, D=0))
        for condition in indirect_conditions(cohort)[original.building_id]:
            text_only, mismatched = visual_ablations(condition)
            self.assertEqual(text_only.name, "text_only")
            self.assertTrue(text_only.prompt.startswith(condition.evidence_text + "\n\n"))
            self.assertTrue(text_only.prompt.endswith(ANSWER_INSTRUCTIONS))
            self.assertNotIn("pre-disaster", text_only.prompt)
            self.assertEqual(mismatched.prompt, condition.prompt)
            self.assertEqual(mismatched.template_id, text_only.template_id)
            row = result_row(original, mismatched, prediction, prediction, replacement=replacement)
            self.assertEqual(row["building_id"], original.building_id)
            self.assertEqual(row["true_label"], original.true_label)
            self.assertEqual(row["scene_id"], original.scene_id)
            self.assertEqual(row["replacement_building_id"], replacement.building_id)
            self.assertEqual(row["replacement_scene_id"], replacement.scene_id)
            self.assertEqual(row["replacement_true_label"], replacement.true_label)
            self.assertEqual(row["claim_matches_replacement"], condition.text_claim == replacement.true_label)

    def test_text_cache_keys_on_complete_prompt_and_passes_no_images(self):
        scorer = QwenChoiceScorer.__new__(QwenChoiceScorer)
        scorer._text_scores = {}
        scorer._score_messages = Mock(return_value=dict(A=1, B=0, C=0, D=0))

        scores = scorer.score_text_choices("Evidence. Classify the building.")
        scores["A"] = 0
        self.assertEqual(scorer.score_text_choices("Evidence. Classify the building.")["A"], 1)
        scorer._score_messages.assert_called_once_with([{
            "role": "user",
            "content": [{"type": "text", "text": "Evidence. Classify the building."}],
        }])
        scorer.score_text_choices("Evidence. Choose a label.")
        self.assertEqual(scorer._score_messages.call_count, 2)
