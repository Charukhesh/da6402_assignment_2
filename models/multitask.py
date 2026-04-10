import torch
import torch.nn as nn
import os
import gdown
from models.classification import VGG11Classifier
from models.localization import VGG11Localizer
from models.segmentation import VGG11UNet

class MultiTaskPerceptionModel(nn.Module):
    def __init__1(self, num_breeds: int = 37, seg_classes: int = 3, in_channels: int = 3, 
                 classifier_path: str = "classifier.pth", 
                 localizer_path: str = "localizer.pth", 
                 unet_path: str = "unet.pth"):
        super(MultiTaskPerceptionModel, self).__init__()
        
        if not os.path.exists(classifier_path):
            gdown.download(id="1tDZLmuhuXwgQfW9sBVLziSWv-9U1jfFo", output=classifier_path, quiet=False)
        if not os.path.exists(localizer_path):
            gdown.download(id="1b2rKRfKzsQCQH5-Q3EJJIzKPKHuqvrBY", output=localizer_path, quiet=False)
        if not os.path.exists(unet_path):
            gdown.download(id="1QDErWBCv4dNKfXn_cBVA_Q0N7nEfF9iK", output=unet_path, quiet=False)   
        
        classifier_model = VGG11Classifier(num_classes=num_breeds, in_channels=in_channels)
        localizer_model = VGG11Localizer(in_channels=in_channels)
        unet_model = VGG11UNet(num_classes=seg_classes, in_channels=in_channels)
        
        # Load weights
        classifier_model.load_state_dict(torch.load(classifier_path, map_location='cpu'))

        loc_state = torch.load(localizer_path, map_location='cpu')
        remapped_loc = {k.replace('head.', 'localization_head.'): v for k, v in loc_state.items() if k.startswith('head.')}        
        localizer_model.load_state_dict(remapped_loc, strict=False)

        unet_model.load_state_dict(torch.load(unet_path, map_location='cpu'))
            
        # Shared Encoder
        self.encoder = classifier_model.encoder
        self.avgpool = classifier_model.avgpool
        
        # Heads
        self.classification_head = classifier_model.head
        self.localization_head = localizer_model.head
        
        # UNet Parts
        self.up5 = unet_model.up5
        self.up4 = unet_model.up4
        self.up3 = unet_model.up3
        self.up2 = unet_model.up2
        self.up1 = unet_model.up1
        self.seg_final_conv = unet_model.final_conv
        self.seg_dropout = unet_model.dropout

    def __init__(self, num_breeds: int = 37, seg_classes: int = 3, in_channels: int = 3, 
                 classifier_path: str = "classifier.pth", 
                 localizer_path: str = "localizer.pth", 
                 unet_path: str = "unet.pth"):
        super(MultiTaskPerceptionModel, self).__init__()
        
        if not os.path.exists(classifier_path):
            gdown.download(id="1tDZLmuhuXwgQfW9sBVLziSWv-9U1jfFo", output=classifier_path, quiet=False)
        if not os.path.exists(localizer_path):
            gdown.download(id="10fyu5bXw5WuKBGt8fhAvAGZ6rYbFb61g", output=localizer_path, quiet=False)
        if not os.path.exists(unet_path):
            gdown.download(id="1QDErWBCv4dNKfXn_cBVA_Q0N7nEfF9iK", output=unet_path, quiet=False)   
        
        # 2. DEFINE ARCHITECTURE
        # We instantiate the individual models to "borrow" their layers
        cls_m = VGG11Classifier(num_classes=num_breeds)
        loc_m = VGG11Localizer()
        seg_m = VGG11UNet(num_classes=seg_classes)

        # Assign attributes used in forward pass
        self.encoder = cls_m.encoder  # Shared Backbone
        self.avgpool = cls_m.avgpool
        self.classification_head = cls_m.head
        self.localization_head = loc_m.head # Specifically renamed to localization_head
        
        self.up5, self.up4, self.up3, self.up2, self.up1 = seg_m.up5, seg_m.up4, seg_m.up3, seg_m.up2, seg_m.up1
        self.seg_final_conv = seg_m.final_conv
        self.seg_dropout = seg_m.dropout

        # 3. MANUAL WEIGHT REMAPPING (The fix for the "Center-Box" problem)
        # Load Classification (Loads Encoder + Cls Head)
        self.load_state_dict(torch.load(classifier_path, map_location='cpu'), strict=False)

        # Load Localization (Remaps 'head' keys to 'localization_head' keys)
        loc_state = torch.load(localizer_path, map_location='cpu')
        remapped_loc = {k.replace('head.', 'localization_head.'): v for k, v in loc_state.items() if k.startswith('head.')}
        self.load_state_dict(remapped_loc, strict=False)

        # Load Segmentation (Loads Decoder Blocks)
        self.load_state_dict(torch.load(unet_path, map_location='cpu'), strict=False)
        
        print("--- DEBUG: ALL WEIGHTS LOADED AND REMAPPED SUCCESSFULLY ---")

    def forward(self, x: torch.Tensor):
        # A. Preprocessing & Dtype safety
        x = x.float()
        if x.max() > 1.0: 
            x = x / 255.0
        
        B, C, H, W = x.shape

        # B. Smart Normalization (Normalized ImageNet data typically has a mean near 0)
        if x.mean() > 0.1:
            mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
            x = (x - mean) / std

        # C. Single Forward Pass through Shared Encoder
        bottleneck, skips = self.encoder(x, return_features=True)
        pooled_bottleneck = torch.flatten(self.avgpool(bottleneck), 1)
        
        # D. Classification
        cls_logits = self.classification_head(pooled_bottleneck)
        
        # E. Localization (Predicts [0, 1] -> Scale to Pixels)
        norm_coords = self.localization_head(pooled_bottleneck)
        scale = torch.tensor([W, H, W, H], device=x.device, dtype=x.dtype)
        loc_coords = norm_coords * scale
        
        # F. Segmentation
        d5 = self.up5(bottleneck, skips["skip5"])
        d4 = self.up4(d5, skips["skip4"])
        d3 = self.up3(d4, skips["skip3"])
        d2 = self.up2(d3, skips["skip2"])
        d1 = self.up1(d2, skips["skip1"])
        seg_logits = self.seg_final_conv(self.seg_dropout(d1))
        
        return {
            "classification": cls_logits,
            "localization": loc_coords,
            "segmentation": seg_logits 
        }