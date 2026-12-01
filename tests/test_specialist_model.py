"""Check the paired model's output and which parameters each stage trains."""

import unittest

import torch

from disaster_model.specialist import PairedResNet18, parameter_counts


class SpecialistModelTest(unittest.TestCase):
    def test_shared_encoder_and_stage_freezing(self):
        model = PairedResNet18(pretrained=False)
        self.assertEqual(parameter_counts(model)["trainable"], 263428)
        model.train()
        self.assertFalse(model.backbone.training)
        pre = torch.randn(1, 3, 64, 64)
        post = torch.randn(1, 3, 64, 64)
        self.assertEqual(tuple(model(pre, post).shape), (1, 4))

        model.set_stage("fine_tune")
        model.train()
        self.assertGreater(parameter_counts(model)["trainable"], 263428)
        self.assertTrue(any(parameter.requires_grad for parameter in model.backbone.layer4.parameters()))
        self.assertFalse(any(parameter.requires_grad for parameter in model.backbone.layer3.parameters()))
        self.assertFalse(any(
            layer.training for layer in model.backbone.modules()
            if isinstance(layer, torch.nn.BatchNorm2d)
        ))


if __name__ == "__main__":
    unittest.main()
