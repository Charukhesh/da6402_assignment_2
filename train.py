import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import wandb
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm
from sklearn.metrics import f1_score
import numpy as np

from data.pets_dataset import OxfordIIITPetDataset
from models import VGG11Classifier, VGG11Localizer, VGG11UNet, MultiTaskPerceptionModel
from losses.iou_loss import IoULoss

def init_weights(m):
    if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)

def calculate_dice(preds, targets, num_classes=3):
    """Calculates Dice Score for segmentation."""
    # Convert logits to class predictions
    preds = torch.argmax(preds, dim=1)
    dice_scores = []
    
    # Calculate Dice per class (usually focusing on foreground/pet)
    for cls in range(num_classes):
        p = (preds == cls).float()
        t = (targets == cls).float()
        intersection = (p * t).sum()
        union = p.sum() + t.sum()
        if union == 0:
            dice_scores.append(1.0) # If both are empty, perfect match
        else:
            dice_scores.append((2. * intersection) / (union + 1e-7))
            
    return torch.tensor(dice_scores).mean().item()

def calculate_batch_iou(pred_boxes, target_boxes):
    """Calculates IoU for a batch of boxes for mAP calculation."""
    # Reuse the logic from your IoULoss but return the IoU values
    p_x1 = pred_boxes[:, 0] - pred_boxes[:, 2] / 2
    p_y1 = pred_boxes[:, 1] - pred_boxes[:, 3] / 2
    p_x2 = pred_boxes[:, 0] + pred_boxes[:, 2] / 2
    p_y2 = pred_boxes[:, 1] + pred_boxes[:, 3] / 2

    t_x1 = target_boxes[:, 0] - target_boxes[:, 2] / 2
    t_y1 = target_boxes[:, 1] - target_boxes[:, 3] / 2
    t_x2 = target_boxes[:, 0] + target_boxes[:, 2] / 2
    t_y2 = target_boxes[:, 1] + target_boxes[:, 3] / 2

    inter_x1 = torch.max(p_x1, t_x1)
    inter_y1 = torch.max(p_y1, t_y1)
    inter_x2 = torch.min(p_x2, t_x2)
    inter_y2 = torch.min(p_y2, t_y2)

    inter_w = (inter_x2 - inter_x1).clamp(min=0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0)
    intersection = inter_w * inter_h
    
    union = (p_x2 - p_x1) * (p_y2 - p_y1) + (t_x2 - t_x1) * (t_y2 - t_y1) - intersection
    return (intersection / (union + 1e-7))

def get_transforms(img_size=224):
    train_transform = A.Compose([
        A.Resize(img_size, img_size),
        #A.RandomResizedCrop(size=(img_size, img_size), scale=(0.8, 1.0)),
        A.HorizontalFlip(p=0.5),
        #A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.05, rotate_limit=15, p=0.5),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ], bbox_params=A.BboxParams(format='coco', label_fields=['class_labels'])) # coco is [x, y, w, h]
    
    val_transform = A.Compose([
        # Similarly for Resize, use height= and width= OR a tuple depending on version
        A.Resize(height=img_size, width=img_size),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    return train_transform, val_transform

def train_one_epoch(model, loader, optimizer, criterion_dict, device, task='classification'):
    model.train()
    total_loss = 0
    
    pbar = tqdm(loader, desc=f"Training {task}")
    for batch in pbar:
        images = batch['image'].to(device)
        
        optimizer.zero_grad()
        
        if task == 'classification':
            labels = batch['label'].to(device)
            outputs = model(images)
            loss = criterion_dict['cls'](outputs, labels)
            
        elif task == 'localization':
            bboxes = batch['bbox'].to(device) # Normalized [0, 1] from dataset
            outputs = model(images)           # Normalized [0, 1] from Model
            loss = criterion_dict['loc'](outputs, bboxes) 
            
        elif task == 'segmentation':
            masks = batch['mask'].to(device)
            outputs = model(images)
            loss = criterion_dict['seg'](outputs, masks)
            
        elif task == 'multitask':
            # Handle all three losses at once
            labels = batch['label'].to(device)
            bboxes = batch['bbox'].to(device)
            masks = batch['mask'].to(device)
            
            outputs = model(images)
            l_cls = criterion_dict['cls'](outputs['classification'], labels)
            l_loc = criterion_dict['loc'](outputs['localization'], bboxes)
            l_seg = criterion_dict['seg'](outputs['segmentation'], masks)
            
            # Simple weighted sum (can be tuned)
            loss = l_cls + l_loc + l_seg
            
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        pbar.set_postfix({'loss': loss.item()})
        
    return total_loss / len(loader)

def validate(model, loader, criterion_dict, device, task='classification'):
    model.eval()
    metrics = {"val_loss": 0}
    
    # Storage for aggregate metrics
    all_preds = []
    all_labels = []
    all_ious = []
    total_dice = 0
    
    with torch.no_grad():
        for batch in loader:
            images = batch['image'].to(device)
            
            if task == 'classification':
                labels = batch['label'].to(device)
                outputs = model(images)
                metrics["val_loss"] += criterion_dict['cls'](outputs, labels).item()
                
                # Store for F1
                all_preds.extend(torch.argmax(outputs, dim=1).cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

            elif task == 'localization':
                bboxes = batch['bbox'].to(device)
                outputs = model(images)
                metrics["val_loss"] += criterion_dict['loc'](outputs, bboxes).item()
                
                # Calculate IoU for mAP
                ious = calculate_batch_iou(outputs, bboxes)
                all_ious += ious.cpu().detach().tolist()

            elif task == 'segmentation':
                masks = batch['mask'].to(device)
                outputs = model(images)
                metrics["val_loss"] += criterion_dict['seg'](outputs, masks).item()
                
                # Aggregate Dice
                total_dice += calculate_dice(outputs, masks)

    # Final Metric Calculations
    num_batches = len(loader)
    metrics["val_loss"] /= num_batches

    if task == 'classification':
        metrics["val_f1"] = f1_score(all_labels, all_preds, average='macro')
        metrics["val_acc"] = np.mean(np.array(all_preds) == np.array(all_labels))
        
    elif task == 'localization':
        iou_array = np.array(all_ious)
        metrics["val_mAP"] = np.mean(iou_array >= 0.5) 
        metrics["val_avg_iou"] = np.mean(iou_array)
        metrics["val_acc_075"] = np.mean(iou_array >= 0.75)

    elif task == 'segmentation':
        metrics["val_dice"] = total_dice / num_batches

    return metrics

import torchvision.models as models
def load_vgg_pretrained_weights(custom_model):
    print("Loading official ImageNet weights (Deep State-Dict Mapping)...")
    official_vgg = models.vgg11_bn(weights=models.VGG11_BN_Weights.IMAGENET1K_V1)
    
    # Filter only Conv and BN layers from both models
    # Note: official_vgg.features contains the layers we need
    off_layers = [m for m in official_vgg.features if isinstance(m, (nn.Conv2d, nn.BatchNorm2d))]
    cust_layers = [m for m in custom_model.modules() if isinstance(m, (nn.Conv2d, nn.BatchNorm2d))]
    
    with torch.no_grad():
        for off, cust in zip(off_layers, cust_layers):
            # load_state_dict copies weights, bias, running_mean, and running_var
            cust.load_state_dict(off.state_dict())
            
    print(f"Successfully transplanted {len(off_layers)} layers with full buffers!")
    return official_vgg.classifier

def main(args):
    # Initialize W&B
    wandb.init(project="DA6401_Assignment2", config=args, name=f"{args.task}_{args.lr}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Data
    train_trans, val_trans = get_transforms()
    full_dataset = OxfordIIITPetDataset(
        root_dir=args.data_path, 
        split='trainval', 
        transform=train_trans, 
        download=True
        )
    
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_set, val_set = random_split(full_dataset, [train_size, val_size])
    # Apply val_transform specifically to validation set
    val_set.dataset.transform = val_trans 

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)

    # Model Selection
    if args.task == 'classification':
        model = VGG11Classifier(num_classes=37, dropout_p=args.dropout).to(device)

        load_vgg_pretrained_weights(model.encoder)
    elif args.task == 'localization':
        model = VGG11Localizer(dropout_p=args.dropout).to(device)

        checkpoint = torch.load("checkpoints/best/best_classification.pth", map_location=device)
        encoder_weights = {k: v for k, v in checkpoint.items() if k.startswith("encoder.")}
        model.load_state_dict(encoder_weights, strict=False)
        print(f"Successfully loaded {len(encoder_weights)} encoder layers from classification checkpoint!")
    elif args.task == 'segmentation':
        model = VGG11UNet(num_classes=3, dropout_p=args.dropout).to(device)
    else:
        model = MultiTaskPerceptionModel().to(device)

    model.apply(init_weights)

    # Losses and Optimizer
    criterion_dict = {
        'cls': nn.CrossEntropyLoss(),
        'loc': IoULoss(),
        'seg': nn.CrossEntropyLoss() # Can add Dice Loss here too
    }
    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5) # Added weight decay
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=3, factor=0.5)

    # Training Loop
    best_val_metric = -1
    for epoch in range(args.epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion_dict, device, args.task)
        val_metrics = validate(model, val_loader, criterion_dict, device, args.task)
        scheduler.step(val_metrics["val_loss"])

        if args.task == 'classification':
            current_metric = val_metrics.get("val_f1", 0)
            metric_name = "F1-Score"
        elif args.task == 'localization':
            current_metric = val_metrics.get("val_mAP", 0)
            metric_name = "mAP"
        elif args.task == 'segmentation':
            current_metric = val_metrics.get("val_dice", 0)
            metric_name = "Dice Score"
        else: # multitask
            # For multitask, you could use an average or a specific primary metric
            current_metric = (val_metrics.get("val_f1", 0) + val_metrics.get("val_dice", 0)) / 2
            metric_name = "Combined Score"
                
        # Log to W&B
        wandb.log({
            "train/loss": train_loss,
            **{f"val/{k}": v for k, v in val_metrics.items()}
        })

        print(f"Epoch {epoch+1} Results:")
        for k, v in val_metrics.items():
            print(f"  {k}: {v:.4f}")

        if current_metric > best_val_metric:
            best_val_metric = current_metric
                        
            save_path = f"checkpoints/best/best_{args.task}.pth"
            torch.save(model.state_dict(), save_path)
            
            print(f"--> New Best {metric_name}: {best_val_metric:.4f}. Model saved to {save_path}")
            wandb.run.summary[f"best_{args.task}_metric"] = best_val_metric
        

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.get_argument = parser.add_argument
    parser.add_argument('--task', type=str, default='classification', choices=['classification', 'localization', 'segmentation', 'multitask'])
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--dropout', type=float, default=0.5)
    
    args = parser.parse_args()
    main(args)