import torch
import torch.nn as nn
from .vgg11 import VGG11Encoder
from .layers import CustomDropout

class VGG11Localizer(nn.Module):
    """VGG11-based localizer."""

    def __init__(self, in_channels: int = 3, dropout_p: float = 0.5):
        """
        Initialize the VGG11Localizer model.
        Args:
            in_channels: Number of input channels.
            dropout_p: Dropout probability for the localization head.
        """
        super(VGG11Localizer, self).__init__()
        
        # Encoder backbone
        self.encoder = VGG11Encoder(in_channels=in_channels)
        
        # Adaptive pooling to flatten spatial features (VGG11 output is 512 channels)
        self.avgpool = nn.AdaptiveAvgPool2d((7, 7))
        
        self.head = nn.Sequential(
            nn.Linear(512 * 7 * 7, 512), # Index 0
            nn.ReLU(True),                # Index 1
            nn.Linear(512, 256),         # Index 2 (File has weight here)
            nn.ReLU(True),                # Index 3
            nn.Linear(256, 4),           # Index 4 (File has weight here)
            nn.Sigmoid()                  # Index 5
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for localization model.
        Args:
            x: Input tensor of shape [B, in_channels, H, W].
        Returns:
            Bounding box coordinates [B, 4] in (x_center, y_center, width, height) 
            format in original image pixel space.
        """
        # Get input image dimensions for scaling
        batch_size, _, H, W = x.shape
        
        # Feature extraction
        x = self.encoder(x)
        x = self.avgpool(x)
        
        # Regression: produces values in [0, 1] due to Sigmoid
        return self.head(torch.flatten(x, 1))