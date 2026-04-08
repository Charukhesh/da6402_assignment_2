import torch
import torch.nn as nn
from models.vgg11 import VGG11Encoder
from models.layers import CustomDropout

class VGG11Classifier(nn.Module):
    """Full classifier = VGG11Encoder + ClassificationHead."""

    def __init__(self, num_classes: int = 37, in_channels: int = 3, dropout_p: float = 0.5):
        """
        Initialize the VGG11Classifier model.
        Args:
            num_classes: Number of output classes.
            in_channels: Number of input channels.
            dropout_p: Dropout probability for the classifier head.
        """
        super(VGG11Classifier, self).__init__()
        
        # The Encoder (Backbone)
        self.encoder = VGG11Encoder(in_channels=in_channels)
        
        # Adaptive Pooling to ensure output is 7x7 regardless of input size
        # VGG11 bottleneck depth is 512 channels
        self.avgpool = nn.AdaptiveAvgPool2d((7, 7))
        
        # Classification Head (Fully Connected Layers)
        # We use BatchNorm1d and our CustomDropout here
        self.head = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.BatchNorm1d(4096),
            nn.ReLU(inplace=True),
            CustomDropout(p=dropout_p),
            
            nn.Linear(4096, 4096),
            nn.BatchNorm1d(4096),
            nn.ReLU(inplace=True),
            CustomDropout(p=dropout_p),
            
            nn.Linear(4096, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for classification model.
        Args:
            x: Input tensor of shape [B, in_channels, H, W].
        Returns:
            Classification logits [B, num_classes].
        """
        # Pass through VGG11 Encoder (Config A)
        # Note: return_features=False is default here
        x = self.encoder(x)
        
        # Pool and Flatten
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        
        # Pass through the modernized classifier head
        logits = self.head(x)
        
        return logits