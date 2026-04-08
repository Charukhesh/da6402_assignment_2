from typing import Dict, Tuple, Union
import torch
import torch.nn as nn

class VGG11Encoder(nn.Module):
    """VGG11-style encoder with optional intermediate feature returns."""

    def __init__(self, in_channels: int = 3):
        """Initialize the VGG11Encoder model."""
        super(VGG11Encoder, self).__init__()
        
        # Block 1: 64
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Block 2: 128
        self.block2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Block 3: 256, 256
        self.block3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Block 4: 512, 512
        self.block4 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True)
        )
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Block 5: 512, 512 (Bottleneck)
        self.block5 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True)
        )
        self.pool5 = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        
        # We store features BEFORE the pooling layers for the U-Net skips
        feat1 = self.block1(x)
        x = self.pool1(feat1)
        
        feat2 = self.block2(x)
        x = self.pool2(feat2)
        
        feat3 = self.block3(x)
        x = self.pool3(feat3)
        
        feat4 = self.block4(x)
        x = self.pool4(feat4)
        
        feat5 = self.block5(x)
        bottleneck = self.pool5(feat5)

        if return_features:
            # The dictionary keys will be used by the U-Net decoder
            feature_dict = {
                "skip1": feat1, # 64 channels
                "skip2": feat2, # 128 channels
                "skip3": feat3, # 256 channels
                "skip4": feat4, # 512 channels
                "skip5": feat5  # 512 channels
            }
            return bottleneck, feature_dict
        
        return bottleneck