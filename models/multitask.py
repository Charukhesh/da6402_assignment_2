import torch
import torch.nn as nn
from models.classification import VGG11Classifier
from models.localization import VGG11Localizer
from models.segmentation import VGG11UNet

class MultiTaskPerceptionModel(nn.Module):
    """Shared-backbone multi-task model."""

    def __init__(self, num_breeds: int = 37, seg_classes: int = 3, in_channels: int = 3, 
                 classifier_path: str = None, localizer_path: str = None, unet_path: str = None):
        """
        Initialize the shared backbone/heads using trained weights.
        Args:
            num_breeds, seg_classes, in_channels: Model configuration.
            classifier_path, localizer_path, unet_path: Paths to trained weights.
        """
        super(MultiTaskPerceptionModel, self).__init__()
        
        # NOTE: The skeleton's gdown is for a specific submission workflow.
        # For local training, we will load files directly.
        # You can uncomment and add your Drive IDs if needed for final submission.
        # import gdown
        # gdown.download(id="<classifier.pth drive id>", output=classifier_path, quiet=False)
        
        # Instantiate the individual models to load their weights
        classifier_model = VGG11Classifier(num_classes=num_breeds, in_channels=in_channels)
        localizer_model = VGG11Localizer(in_channels=in_channels)
        unet_model = VGG11UNet(num_classes=seg_classes, in_channels=in_channels)
        
        # Load weights into each model
        if classifier_path:
            classifier_model.load_state_dict(torch.load(classifier_path, map_location='cpu'))
        if localizer_path:
            localizer_model.load_state_dict(torch.load(localizer_path, map_location='cpu'))
        if unet_path:
            unet_model.load_state_dict(torch.load(unet_path, map_location='cpu'))
            
        # Steal the components to build the unified model
        # The encoder is shared, so we take it from one of the models
        self.encoder = classifier_model.encoder
        
        # Task-specific heads and components
        self.avgpool = classifier_model.avgpool
        self.classification_head = classifier_model.head
        self.localization_head = localizer_model.head
        
        # The U-Net decoder is more complex, so we take all its parts
        self.up5 = unet_model.up5
        self.up4 = unet_model.up4
        self.up3 = unet_model.up3
        self.up2 = unet_model.up2
        self.up1 = unet_model.up1
        self.seg_final_conv = unet_model.final_conv
        self.seg_dropout = unet_model.dropout


    def forward(self, x: torch.Tensor):
        """
        Forward pass for multi-task model. Performs a SINGLE pass through the encoder.
        Args:
            x: Input tensor of shape [B, in_channels, H, W].
        Returns:
            A dict with 'classification', 'localization', and 'segmentation' outputs.
        """
        B, C, H, W = x.shape
        
        # Single Encoder Pass
        bottleneck, skips = self.encoder(x, return_features=True)
        
        # Classification
        cls_feat = self.avgpool(bottleneck)
        cls_feat = torch.flatten(cls_feat, 1)
        cls_logits = self.classification_head(cls_feat)
        
        # Localization
        loc_feat = self.avgpool(bottleneck)
        loc_feat = torch.flatten(loc_feat, 1)
        # Head outputs normalized coords, scale to pixel space
        normalized_coords = self.localization_head(loc_feat)
        scale = torch.tensor([W, H, W, H], device=x.device, dtype=x.dtype)
        loc_coords = normalized_coords * scale
        
        # Segmentation
        d5 = self.up5(bottleneck, skips["skip5"])
        d4 = self.up4(d5, skips["skip4"])
        d3 = self.up3(d4, skips["skip3"])
        d2 = self.up2(d3, skips["skip2"])
        d1 = self.up1(d2, skips["skip1"])
        
        out = self.seg_dropout(d1)
        seg_logits = self.seg_final_conv(out)
        
        return {
            "classification": cls_logits,
            "localization": loc_coords,
            "segmentation": seg_logits,
        }