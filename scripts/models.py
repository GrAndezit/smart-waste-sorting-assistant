import torch
import torch.nn as nn


class ConvBlock(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2)
        )

    def forward(self, x):
        return self.block(x)


class BaselineCNN(nn.Module):

    def __init__(self, num_classes=7, dropout=0.3):
        super().__init__()

        self.features = nn.Sequential(
            ConvBlock(3, 32),
            ConvBlock(32, 64),
            ConvBlock(64, 128),
            ConvBlock(128, 256)
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = self.classifier(x)

        return x




from torchvision.models import (
    efficientnet_b0,
    EfficientNet_B0_Weights
)


class EfficientNetFrozen(nn.Module):

    def __init__(
        self,
        num_classes=7,
        dropout=0.3,
        pretrained=True
    ):
        super().__init__()

        weights = (
            EfficientNet_B0_Weights.DEFAULT
            if pretrained else None
        )

        self.model = efficientnet_b0(
            weights=weights
        )

        # Freeze pretrained parameters
        for param in self.model.parameters():
            param.requires_grad = False

        in_features = (
            self.model.classifier[1].in_features
        )

        # Replace classification head
        self.model.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, num_classes)
        )

        self.model.features.eval()

    def train(self, mode=True):

        super().train(mode)

        # Keep frozen BatchNorm layers
        # and stochastic depth in evaluation mode
        self.model.features.eval()

        return self

    def forward(self, x):
        return self.model(x)
    

class EfficientNetFineTuned(EfficientNetFrozen):

    def __init__(
        self,
        num_classes=7,
        dropout=0.3,
        pretrained=False,
        unfreeze_blocks=2
    ):
        super().__init__(
            num_classes=num_classes,
            dropout=dropout,
            pretrained=pretrained
        )

        self.unfreeze_blocks = unfreeze_blocks

        if not 1 <= unfreeze_blocks <= len(self.model.features):
            raise ValueError("Invalid number of unfrozen blocks")

        # Unfreeze the last backbone blocks
        for block in self.model.features[-unfreeze_blocks:]:
            for param in block.parameters():
                param.requires_grad = True

    def train(self, mode=True):

        super().train(mode)

        if mode:

            # Keep frozen backbone blocks in evaluation mode
            self.model.features.eval()

            # Enable training for unfrozen blocks
            for block in self.model.features[-self.unfreeze_blocks:]:
                block.train()

            # Keep BatchNorm statistics fixed
            for module in self.model.features.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()

            self.model.classifier.train()

        return self


if __name__ == "__main__":
    model = BaselineCNN()

    x = torch.randn(4, 3, 224, 224)
    output = model(x)

    parameters = sum(
        p.numel() for p in model.parameters()
    )

    print(model)
    print(f"\nOutput shape: {output.shape}")
    print(f"Total parameters: {parameters:,}")