import os
import random
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import xml.etree.ElementTree as ET
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2

from models.multitask import MultiTaskPerceptionModel

# ---------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------
def calculate_iou(box1, box2):
    x1, y1 = max(box1[0], box2[0]), max(box1[1], box2[1])
    x2, y2 = min(box1[2], box2[2]), min(box1[3], box2[3])
    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = box1_area + box2_area - inter_area
    return inter_area / union_area if union_area > 0 else 0.0

def get_gt_box(xml_path):
    bbox = ET.parse(xml_path).getroot().find('object').find('bndbox')
    return [float(bbox.find('xmin').text), float(bbox.find('ymin').text), 
            float(bbox.find('xmax').text), float(bbox.find('ymax').text)]

def get_labels_dict(txt_path):
    """Reads trainval.txt to get the exact integer label for each image."""
    labels_dict = {}
    with open(txt_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if parts:
                labels_dict[parts[0]] = int(parts[1]) - 1
    return labels_dict

# ---------------------------------------------------------
# MAIN TEST SCRIPT
# ---------------------------------------------------------
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Initialize Actual Multi-Task Model
    print("Loading Multi-Task Perception Model...")
    model = MultiTaskPerceptionModel().to(device)
    model.eval()
    
    # 2. Map Datapaths
    img_dir = "data/images"
    xml_dir = "data/annotations/xmls"
    mask_dir = "data/annotations/trimaps"
    txt_path = "data/annotations/trainval.txt"
    
    labels_dict = get_labels_dict(txt_path)
    
    # Find an image that has an XML (Not all Oxford Pets have bounding boxes!)
    valid_imgs = [
        name for name in labels_dict.keys()
        if os.path.exists(os.path.join(img_dir, f"{name}.jpg")) and 
           os.path.exists(os.path.join(xml_dir, f"{name}.xml")) and
           os.path.exists(os.path.join(mask_dir, f"{name}.png"))
    ]
    
    random_name = random.choice(valid_imgs)
    img_path = os.path.join(img_dir, f"{random_name}.jpg")
    xml_path = os.path.join(xml_dir, f"{random_name}.xml")
    mask_path = os.path.join(mask_dir, f"{random_name}.png")
    
    print(f"\nTesting on image: {random_name}")

    # 3. Load Ground Truths
    # A. Class
    gt_class_id = labels_dict[random_name]
    class_name = random_name.rsplit('_', 1)[0] # e.g. "Abyssinian"
    
    # B. Image
    img_pil = Image.open(img_path).convert("RGB")
    img_np = np.array(img_pil)
    orig_H, orig_W = img_np.shape[:2]

    #img_pil = img_pil.resize((224, 224))
    #img_np = np.array(img_pil)
    
    # C. Bounding Box
    gt_box = get_gt_box(xml_path)

    # scale factors
    scale_x = 224 / orig_W
    scale_y = 224 / orig_H

    # scaled GT box
    #gt_box = [
    #    gt_box[0] * scale_x,  # xmin
    #    gt_box[1] * scale_y,  # ymin
    #    gt_box[2] * scale_x,  # xmax
     #   gt_box[3] * scale_y   # ymax
    #]
    
    # D. Segmentation Mask
    gt_mask = np.array(Image.open(mask_path))
    gt_mask = (gt_mask - 1).astype(np.int64) # 1,2,3 -> 0,1,2

    # 4. CREATE RAW TENSOR (Mimicking autograder exactly)
    transform = A.Compose([
        #A.Resize(224, 224),
        #A.Normalize(),
        ToTensorV2()
    ])
    input_tensor = transform(image=img_np)["image"].unsqueeze(0).to(device)
    #raw_tensor = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0).to(device)
    
    # 5. Model Inference
    with torch.no_grad():
        outputs = model(input_tensor)
        
        # Parse outputs
        cls_logits = outputs["classification"]
        loc_coords = outputs["localization"]
        seg_logits = outputs["segmentation"]

    # --- PROCESS PREDICTIONS ---
    # 1. Classification Pred
    pred_class_id = torch.argmax(cls_logits, dim=1).item()
    
    # 2. Localization Pred
    cx_pred, cy_pred, w_pred, h_pred = loc_coords[0].cpu().numpy()
    pred_box = [cx_pred - w_pred/2, cy_pred - h_pred/2, cx_pred + w_pred/2, cy_pred + h_pred/2]
    iou = calculate_iou(pred_box, gt_box)
    
    # 3. Segmentation Pred
    # Just in case the MultiTask forward didn't interpolate, we force it to match the image here
    if seg_logits.shape[2:] != (orig_H, orig_W):
        seg_logits = F.interpolate(seg_logits, size=(orig_H, orig_W), mode='bilinear', align_corners=False)
    pred_mask = torch.argmax(seg_logits, dim=1).squeeze(0).cpu().numpy()

    print(f"-> Classification: GT={gt_class_id}, Pred={pred_class_id} (Match: {gt_class_id == pred_class_id})")
    print(f"-> Localization: IoU={iou:.4f} (Passes 0.75: {iou > 0.75})")

    # ---------------------------------------------------------
    # VISUALIZATION
    # ---------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # -- Plot 1: Classification & Localization --
    axes[0].imshow(img_pil)
    axes[0].add_patch(patches.Rectangle((gt_box[0], gt_box[1]), gt_box[2]-gt_box[0], gt_box[3]-gt_box[1],
                                        linewidth=3, edgecolor='green', facecolor='none', label='GT Box'))
    axes[0].add_patch(patches.Rectangle((pred_box[0], pred_box[1]), pred_box[2]-pred_box[0], pred_box[3]-pred_box[1],
                                        linewidth=3, edgecolor='red', facecolor='none', linestyle='--', label=f'Pred Box (IoU: {iou:.2f})'))
    
    title_color = "green" if gt_class_id == pred_class_id else "red"
    axes[0].set_title(f"Class: {class_name}\nPred ID: {pred_class_id} | GT ID: {gt_class_id}", color=title_color, fontsize=14)
    axes[0].legend()
    axes[0].axis('off')

    # -- Plot 2: GT Segmentation --
    axes[1].imshow(img_pil)
    axes[1].imshow(gt_mask, alpha=0.5, cmap='jet')
    axes[1].set_title("Ground Truth Segmentation", fontsize=14)
    axes[1].axis('off')

    # -- Plot 3: Predicted Segmentation --
    axes[2].imshow(img_pil)
    axes[2].imshow(pred_mask, alpha=0.5, cmap='jet')
    axes[2].set_title("Predicted Segmentation", fontsize=14)
    axes[2].axis('off')

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()