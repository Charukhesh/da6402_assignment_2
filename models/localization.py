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
        
        # Regression Head
        self.head = nn.Sequential(
            nn.Linear(512 * 7 * 7, 512),
            nn.ReLU(inplace=True),
            CustomDropout(p=dropout_p),
            
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            
            nn.Linear(256, 4),
            # We use Sigmoid to get normalized [0, 1] values first, 
            # then scale them to pixels in the forward pass.
            nn.Sigmoid() 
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
        x_feat = self.encoder(x)
        x_feat = self.avgpool(x_feat)
        x_feat = torch.flatten(x_feat, 1)
        
        # Regression: produces values in [0, 1] due to Sigmoid
        normalized_coords = self.head(x_feat)
        
        # Scale back to pixel space as required by the skeleton docstring
        # normalized_coords: [cx, cy, w, h] (all 0-1)
        # We need a scale vector: [W, H, W, H]
        scale = torch.tensor([W, H, W, H], device=x.device, dtype=x.dtype)
        
        pixel_coords = normalized_coords * scale
        
        return pixel_coords