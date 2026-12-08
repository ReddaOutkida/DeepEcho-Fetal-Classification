"""Model factory and parameter counter for EfficientNet-B0 and DenseNet121."""

import torch.nn as nn
from torchvision.models import (
    DenseNet121_Weights,
    EfficientNet_B0_Weights,
    densenet121,
    efficientnet_b0,
)


def build_model(name: str, num_classes: int = 6, pretrained: bool = True) -> nn.Module:
    """Build a torchvision backbone with a 6-class linear head."""
    if name == "efficientnet_b0":
        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = efficientnet_b0(weights=weights)
        # Keep model.classifier[0] Dropout and replace only the final Linear layer.
        model.classifier[1] = nn.Linear(1280, num_classes)
        return model
    if name == "densenet121":
        weights = DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        model = densenet121(weights=weights)
        model.classifier = nn.Linear(1024, num_classes)
        return model
    raise ValueError(f"Unsupported model name '{name}'. Expected 'efficientnet_b0' or 'densenet121'.")


def count_params(model: nn.Module) -> dict[str, int]:
    """Return total and trainable parameter counts for a model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}
