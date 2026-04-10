import os
import torch
import numpy as np
from PIL import Image
import xml.etree.ElementTree as ET
from torch.utils.data import Dataset
import urllib.request
import tarfile

class OxfordIIITPetDataset(Dataset):
    def __init__(self, root_dir, split='trainval', transform=None, download=False):
        self.root_dir = root_dir
        self.transform = transform
        
        if download:
            self._download()

        self.images_dir = os.path.join(root_dir, 'images')
        self.annotations_dir = os.path.join(root_dir, 'annotations')
        self.xml_dir = os.path.join(self.annotations_dir, 'xmls')
        self.mask_dir = os.path.join(self.annotations_dir, 'trimaps')

        if not os.path.exists(self.images_dir) or not os.path.exists(self.annotations_dir):
            raise RuntimeError("Dataset not found. Please set download=True.")

        # Load the list of image names for the split
        split_file = os.path.join(self.annotations_dir, f'{split}.txt')
        self.image_names = []
        self.labels = []
        
        with open(split_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if not parts: continue
                self.image_names.append(parts[0])
                self.labels.append(int(parts[1]) - 1)

    def _download(self):
        """Downloads and extracts the dataset if not already present."""
        os.makedirs(self.root_dir, exist_ok=True)
        urls = [
            "https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz",
            "https://www.robots.ox.ac.uk/~vgg/data/pets/data/annotations.tar.gz"
        ]
        
        for url in urls:
            filename = url.split('/')[-1]
            filepath = os.path.join(self.root_dir, filename)
            
            if not os.path.exists(filepath):
                print(f"Downloading {url}...")
                urllib.request.urlretrieve(url, filepath)
                print(f"Extracting {filename}...")
                with tarfile.open(filepath, 'r:gz') as tar:
                    tar.extractall(path=self.root_dir)
            else:
                print(f"{filename} already exists, skipping download.")

    def _parse_bbox(self, xml_path, width, height):
        """Parses XML and returns pixel coordinates [cx, cy, w, h]"""
        tree = ET.parse(xml_path)
        root = tree.getroot()
        bbox = root.find('object').find('bndbox')
        xmin = float(bbox.find('xmin').text)
        ymin = float(bbox.find('ymin').text)
        xmax = float(bbox.find('xmax').text)
        ymax = float(bbox.find('ymax').text)
        
        w = (xmax - xmin)
        h = (ymax - ymin)
        cx = xmin + w/2
        cy = ymin + h/2
        # Return as pixel values to match VGG11Localizer skeleton
        return np.array([cx/width, cy/height, w/width, h/height], dtype=np.float32)

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, idx):
        img_name = self.image_names[idx]
        img_path = os.path.join(self.images_dir, f'{img_name}.jpg')
        
        # Load image and get original dimensions
        image = np.array(Image.open(img_path).convert("RGB"))
        H, W = image.shape[:2] # Numpy format is (H, W, C)
        
        label = self.labels[idx]

        mask_path = os.path.join(self.mask_dir, f'{img_name}.png')
        mask = np.array(Image.open(mask_path))
        mask = (mask - 1).astype(np.float32)

        # Parse Bbox (returns normalized [cx, cy, w, h])
        xml_path = os.path.join(self.xml_dir, f'{img_name}.xml')
        if os.path.exists(xml_path):
            bbox = self._parse_bbox(xml_path, W, H)
        else:
            bbox = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)

        if self.transform:
            # Albumentations 'coco' format is [xmin, ymin, width, height]
            # Convert our [cx, cy, w, h] to [xmin, ymin, w, h]
            xmin = bbox[0] - bbox[2] / 2
            ymin = bbox[1] - bbox[3] / 2
            alb_bbox = [xmin, ymin, bbox[2], bbox[3]]

            # Apply transformation
            # Note: We pass [alb_bbox] because Albumentations expects a list of boxes
            augmented = self.transform(
                image=image, 
                mask=mask, 
                bboxes=[alb_bbox], 
                class_labels=[label]
            )
            
            image = augmented['image']
            mask = augmented['mask']
            
            # Retrieve transformed bbox
            if len(augmented['bboxes']) > 0:
                new_bbox = augmented['bboxes'][0]
                # Convert [xmin, ymin, w, h] back to [cx, cy, w, h]
                cx = new_bbox[0] + new_bbox[2] / 2
                cy = new_bbox[1] + new_bbox[3] / 2
                bbox = np.array([cx, cy, new_bbox[2], new_bbox[3]], dtype=np.float32)
            else:
                # If the transform (like a tight crop) removed the box, return zeros
                bbox = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)

        return {
            "image": image,              # Tensor [3, 224, 224]
            "label": torch.tensor(label, dtype=torch.long),
            "bbox": torch.tensor(bbox, dtype=torch.float32), # Normalized [0, 1]
            "mask": torch.as_tensor(mask, dtype=torch.long)
        }