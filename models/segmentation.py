import torch
import torch.nn as nn
from models.vgg11 import VGG11Encoder
from models.layers import CustomDropout

class DecoderBlock(nn.Module):
    """Helper module for one stage of the U-Net decoder."""
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        # Learnable Upsampling
        self.upsample = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        
        # Convolutions after concatenation (fusion_channels = out_channels + skip_channels)
        self.conv = nn.Sequential(
            nn.Conv2d(out_channels + skip_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x, skip):
        x = self.upsample(x)
        # Feature Fusion: Concatenate along channel dimension (dim 1)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)

class VGG11UNet(nn.Module):
    """U-Net style segmentation network."""

    def __init__(self, num_classes: int = 3, in_channels: int = 3, dropout_p: float = 0.5):
        super(VGG11UNet, self).__init__()
        
        # The Encoder (Contracting Path)
        self.encoder = VGG11Encoder(in_channels=in_channels)
        
        # The Decoder (Expansive Path)
        # stage 5: 512 (bottleneck) -> 512. Skip5 is 512. Result 512.
        self.up5 = DecoderBlock(512, 512, 512)
        # stage 4: 512 -> 512. Skip4 is 512. Result 512.
        self.up4 = DecoderBlock(512, 512, 512)
        # stage 3: 512 -> 256. Skip3 is 256. Result 256.
        self.up3 = DecoderBlock(512, 256, 256)
        # stage 2: 256 -> 128. Skip2 is 128. Result 128.
        self.up2 = DecoderBlock(256, 128, 128)
        # stage 1: 128 -> 64. Skip1 is 64. Result 64.
        self.up1 = DecoderBlock(128, 64, 64)

        # Final segmentation head
        self.final_conv = nn.Conv2d(64, num_classes, kernel_size=1)
        self.dropout = CustomDropout(p=dropout_p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for segmentation model."""
        # Get skip connections from encoder
        bottleneck, skips = self.encoder(x, return_features=True)
        
        # Progressive upsampling and fusion
        # skips dictionary: skip1(64), skip2(128), skip3(256), skip4(512), skip5(512)
        d5 = self.up5(bottleneck, skips["skip5"])
        d4 = self.up4(d5, skips["skip4"])
        d3 = self.up3(d4, skips["skip3"])
        d2 = self.up2(d3, skips["skip2"])
        d1 = self.up1(d2, skips["skip1"])
        
        # Final prediction
        # Applying dropout before final 1x1 conv to regularize pixel-wise predictions
        out = self.dropout(d1)
        logits = self.final_conv(out)
        
        return logits