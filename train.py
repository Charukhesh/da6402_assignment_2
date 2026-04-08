import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import wandb
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm

from data.pets_dataset import OxfordIIITPetDataset
from models import VGG11Classifier, VGG11Localizer, VGG11UNet, MultiTaskPerceptionModel
from losses.iou_loss import IoULoss

def get_transforms(img_size=224):
    train_transform = A.Compose([
        A.Resize(img_size, img_size),
        A.HorizontalFlip(p=0.5),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    val_transform = A.Compose([
        A.Resize(img_size, img_size),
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
            bboxes = batch['bbox'].to(device)
            # We need to scale the targets because images were resized to 224x224
            images = batch['image'].to(device)
            B, _, H_resized, W_resized = images.shape

            outputs = model(images)
            # Skeleton asked for pixel-space, but loss usually works best on normalized
            # If model outputs pixels, divide by image size here or ensure labels are pixels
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
    val_loss = 0
    # Add metric calculation here (F1, Dice, mAP as per PDF)
    
    with torch.no_grad():
        for batch in loader:
            images = batch['image'].to(device)
            if task == 'classification':
                labels = batch['label'].to(device)
                outputs = model(images)
                val_loss += criterion_dict['cls'](outputs, labels).item()
            # ... repeat logic for other tasks ...
            
    return val_loss / len(loader)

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
    elif args.task == 'localization':
        model = VGG11Localizer(dropout_p=args.dropout).to(device)
    elif args.task == 'segmentation':
        model = VGG11UNet(num_classes=3, dropout_p=args.dropout).to(device)
    else:
        model = MultiTaskPerceptionModel().to(device)

    # Losses and Optimizer
    criterion_dict = {
        'cls': nn.CrossEntropyLoss(),
        'loc': IoULoss(),
        'seg': nn.CrossEntropyLoss() # Can add Dice Loss here too
    }
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # Training Loop
    for epoch in range(args.epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion_dict, device, args.task)
        val_loss = validate(model, val_loader, criterion_dict, device, args.task)
        
        print(f"Epoch {epoch+1}/{args.epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        
        # Log to W&B
        wandb.log({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            })
        
        # Save checkpoints
        if (epoch + 1) % 5 == 0:
            torch.save(model.state_dict(), f"checkpoints/{args.task}_epoch_{epoch+1}.pth")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.get_argument = parser.add_argument
    parser.add_argument('--task', type=str, default='classification', choices=['classification', 'localization', 'segmentation', 'multitask'])
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--dropout', type=float, default=0.5)
    
    args = parser.parse_args()
    main(args)