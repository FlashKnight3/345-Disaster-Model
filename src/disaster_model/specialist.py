"""Paired xBD crop dataset and shared-weight ResNet18 damage classifier."""

import json
from pathlib import Path
import random

from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms.functional import pil_to_tensor

from .conditions import DAMAGE_LABELS


IMAGENET_MEAN = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
IMAGENET_STD = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)


class PairedCropDataset(Dataset):
    """Read the same 256-pixel marked crops used by Qwen, without center cropping."""

    def __init__(self, manifest: str | Path, augment: bool = False):
        self.manifest = Path(manifest)
        self.rows = [json.loads(line) for line in self.manifest.read_text(encoding="utf-8").splitlines() if line]
        if not self.rows:
            raise ValueError(f"Empty manifest: {self.manifest}")
        self.augment = augment
        self.label_to_index = {label: index for index, label in enumerate(DAMAGE_LABELS)}
        for row in self.rows:
            if row["true_label"] not in self.label_to_index:
                raise ValueError(f"Unknown label: {row['true_label']}")
            for key in ("pre_image", "post_image"):
                if not (self.manifest.parent / row[key]).is_file():
                    raise FileNotFoundError(self.manifest.parent / row[key])

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        images = []
        for key in ("pre_image", "post_image"):
            with Image.open(self.manifest.parent / row[key]) as source:
                image = source.convert("RGB")
                if image.size != (256, 256):
                    raise ValueError(f"Expected 256 x 256 crop: {row['building_id']}")
                images.append(pil_to_tensor(image).float().div_(255.0))
        pre, post = images
        if self.augment:
            # One random geometry is applied identically to both images.
            quarter_turns = random.randrange(4)
            pre, post = torch.rot90(pre, quarter_turns, (1, 2)), torch.rot90(post, quarter_turns, (1, 2))
            if random.random() < 0.5:
                pre, post = torch.flip(pre, (2,)), torch.flip(post, (2,))
            if random.random() < 0.5:
                pre, post = torch.flip(pre, (1,)), torch.flip(post, (1,))
        pre = (pre - IMAGENET_MEAN) / IMAGENET_STD
        post = (post - IMAGENET_MEAN) / IMAGENET_STD
        return pre, post, self.label_to_index[row["true_label"]]


class PairedResNet18(nn.Module):
    """Encode pre/post images with one ResNet18 and classify their concatenation."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = resnet18(weights=weights)
        self.backbone.fc = nn.Identity()  # 512 features per image
        self.head = nn.Sequential(
            nn.Linear(1024, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 4)
        )
        self.stage = "head"
        self.set_stage("head")

    def set_stage(self, stage: str) -> None:
        if stage not in {"head", "fine_tune"}:
            raise ValueError(f"Unknown training stage: {stage}")
        self.stage = stage
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        if stage == "fine_tune":
            for parameter in self.backbone.layer4.parameters():
                parameter.requires_grad = True
            # Small satellite batches should not rewrite ImageNet BN statistics.
            for layer in self.backbone.modules():
                if isinstance(layer, nn.BatchNorm2d):
                    for parameter in layer.parameters():
                        parameter.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            if self.stage == "head":
                self.backbone.eval()
            else:
                for layer in self.backbone.modules():
                    if isinstance(layer, nn.BatchNorm2d):
                        layer.eval()
        return self

    def forward(self, pre: torch.Tensor, post: torch.Tensor) -> torch.Tensor:
        if self.stage == "head":
            with torch.no_grad():
                before = self.backbone(pre)
                after = self.backbone(post)
        else:
            before = self.backbone(pre)
            after = self.backbone(post)
        return self.head(torch.cat((before, after), dim=1))


def parameter_counts(model: nn.Module) -> dict[str, int]:
    return {
        "total": sum(parameter.numel() for parameter in model.parameters()),
        "trainable": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
    }
