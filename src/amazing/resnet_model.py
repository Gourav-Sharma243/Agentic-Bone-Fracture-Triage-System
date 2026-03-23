import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet18_Weights


class FractureResNet18(nn.Module):

    def __init__(self, num_classes: int = 2, freeze_backbone: bool = True):
        super().__init__()

        self.backbone = models.resnet18(weights=ResNet18_Weights.DEFAULT)

        old_conv1 = self.backbone.conv1
        new_conv1 = nn.Conv2d(
            1, 64,
            kernel_size=old_conv1.kernel_size,
            stride=old_conv1.stride,
            padding=old_conv1.padding,
            bias=old_conv1.bias is not None,
        )
        with torch.no_grad():
            new_conv1.weight.copy_(old_conv1.weight.mean(dim=1, keepdim=True))
        self.backbone.conv1 = new_conv1

        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, num_classes)

        if freeze_backbone:
            self.freeze_backbone()

    def freeze_backbone(self):
        for name, param in self.backbone.named_parameters():
            if not name.startswith("fc"):
                param.requires_grad = False

    def unfreeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = True

    def forward(self, x):
        return self.backbone(x)
