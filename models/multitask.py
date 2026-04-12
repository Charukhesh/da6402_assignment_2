import torch
import torch.nn as nn
import os
import gdown
import torch.nn.functional as F
from models.classification import VGG11Classifier
from models.localization import VGG11Localizer
from models.segmentation import VGG11UNet

class MultiTaskPerceptionModel(nn.Module):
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
        
        classifier_model = VGG11Classifier(num_classes=num_breeds, in_channels=in_channels)
        localizer_model = VGG11Localizer(in_channels=in_channels)
        unet_model = VGG11UNet(num_classes=seg_classes, in_channels=in_channels)
        
        # Load weights
        if os.path.exists(classifier_path):
            classifier_model.load_state_dict(torch.load(classifier_path, map_location='cpu'))
        if os.path.exists(localizer_path):
            localizer_model.load_state_dict(torch.load(localizer_path, map_location='cpu'))
        if os.path.exists(unet_path):
            unet_model.load_state_dict(torch.load(unet_path, map_location='cpu'))
        
        # Shared Encoder
        self.encoder = classifier_model.encoder
        self.avgpool = classifier_model.avgpool
        
        # Heads
        self.classification_head = classifier_model.head
        self.localization_head = localizer_model.head
        # self.localization_head = localizer_model
        
        # UNet Parts
        self.up5 = unet_model.up5
        self.up4 = unet_model.up4
        self.up3 = unet_model.up3
        self.up2 = unet_model.up2
        self.up1 = unet_model.up1
        self.seg_final_conv = unet_model.final_conv
        self.seg_dropout = unet_model.dropout

    def forward(self, x: torch.Tensor):
        _, _, H, W = x.shape

        x = x.float()
        print("Min", x.min(), "Max",x.max())
        print("Mean", x.mean(),"Std", x.std())
        print("Size",x.shape[-2:])
        
        '''
        # Scaling
        x = x / 255.0 

        # Normalizing
        mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
        x = (x - mean) / std

        # Resizing
        if x.shape[-2:] != (224, 224): 
           x = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)

        print("Min", x.min(), "Max",x.max())
        print("Mean", x.mean(),"Std", x.std())
        print("Size",x.shape[-2:])
        '''
        
        # 1. Shared Encoder Pass
        bottleneck, skips = self.encoder(x, return_features=True)
        
        # 2. Classification
        cls_feat = self.avgpool(bottleneck)
        cls_logits = self.classification_head(torch.flatten(cls_feat, 1))
        
        # 3. Localization
        # Head returns [0, 1]. Multiply by pixels [W, H, W, H]
        norm_coords = self.localization_head(torch.flatten(self.avgpool(bottleneck), 1))
        # norm_coords = self.localization_head(x)
        print("Norm min", norm_coords.min().item(), "Norm max", norm_coords.max().item())
        scale = torch.tensor([W, H, W, H], device=x.device, dtype=x.dtype).view(1, 4)
        loc_coords = norm_coords * scale
        print(loc_coords[0])
        
        # 4. Segmentation
        d5 = self.up5(bottleneck, skips["skip5"])
        d4 = self.up4(d5, skips["skip4"])
        d3 = self.up3(d4, skips["skip3"])
        d2 = self.up2(d3, skips["skip2"])
        d1 = self.up1(d2, skips["skip1"])
        
        seg_logits = self.seg_final_conv(self.seg_dropout(d1))
        if seg_logits.shape[-2:] != (H, W):
            seg_logits = F.interpolate(seg_logits, size=(H, W), mode='bilinear', align_corners=False)

        return {
            "classification": cls_logits,
            "localization": loc_coords,
            "segmentation": seg_logits 
        }
