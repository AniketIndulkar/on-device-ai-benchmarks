"""Shared paths, preprocessing and model loading for every script."""
import os
from pathlib import Path

import certifi
import torch
from torch import nn
from torchvision import datasets, models, transforms

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "hymenoptera_data"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
CLASSES = ["ants", "bees"]
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# python.org builds of Python on macOS ship without root certificates.
os.environ.setdefault("SSL_CERT_FILE", certifi.where())

# Keep the pretrained download inside the project (git-ignored).
torch.hub.set_dir(str(ROOT / "data" / "torch-hub"))

# Geometry only. The Android assets are saved after this step, so the phone
# never resizes an image and cannot disagree with Python about resampling.
crop = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])
to_tensor = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
eval_transform = transforms.Compose([crop, to_tensor])


def eval_dataset(split: str) -> datasets.ImageFolder:
    dataset = datasets.ImageFolder(DATA / split, eval_transform)
    assert dataset.classes == CLASSES
    return dataset


def new_model(pretrained: bool) -> nn.Module:
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    return model


def load_trained() -> nn.Module:
    model = new_model(pretrained=False)
    model.load_state_dict(torch.load(MODELS / "resnet18.pt", map_location="cpu", weights_only=True))
    return model.eval()
