import torch
import torch.nn as nn
from torchvision import models

def create_mobilenet_v2(num_classes: int, pretrained: bool = True):
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model

def freeze_backbone(model: nn.Module, freeze: bool = True):
    for name, param in model.named_parameters():
        if "classifier.1" in name:
            param.requires_grad = True
        else:
            param.requires_grad = not freeze
    return model

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
