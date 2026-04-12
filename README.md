# [Github Repo Link](https://github.com/Charukhesh/da6402_assignment_2.git)

# [W&B Report Link](https://api.wandb.ai/links/charukhesh-indian-institute-of-technology-madras/p2udj5t8)

# Multi-Task Perception Model

This repository contains a unified Deep Learning pipeline for Multi-Task Perception using the **Oxford-IIIT Pet Dataset**. The project implements a shared **VGG11** backbone to simultaneously perform three distinct computer vision tasks:
1.  **Fine-Grained Classification:** Identifying 37 different breeds of cats and dogs.
2.  **Object Localization:** Predicting bounding box coordinates $[cx, cy, w, h]$ for the subject.
3.  **Semantic Segmentation:** Generating pixel-level trimap masks (Pet, Background, and Border).

## Project Structure

```text
DA6402_ASSIGNMENT_2/
├── checkpoints/             # Saved model weights during training
├── data/                    # Dataset management
│   └── pets_dataset.py      # Custom Dataset class (YOLO format support)
├── losses/                  # Custom loss implementations
│   ├── iou_loss.py          # Intersection over Union Loss for localization
│   └── dice_loss.py         # Dice Loss for imbalanced segmentation
├── models/                  # Architecture definitions
│   ├── vgg11.py             # Shared VGG11-BN Encoder backbone
│   ├── layers.py            # Custom Dropout and utility layers
│   ├── classification.py    # VGG11 Classification Head
│   ├── localization.py      # VGG11 Localization Head
│   ├── segmentation.py      # U-Net Symmetric Decoder
│   └── multitask.py         # Unified Multi-Task Inference Pipeline
├── train.py                 # Main training script
├── inference.py                  # Evaluation script for the unified pipeline
├── requirements.txt         # Dependencies 
```

## Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Charukhesh/da6402_assignment_2.git
   cd DA6402_ASSIGNMENT_2
   ```

2. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Prepare Dataset:**
   The dataset will automatically download and extract into the `data/` folder upon running the training or test scripts if it is not already present.

## Model Architecture

### Shared Backbone
The core of the system is a **VGG11** encoder. It uses Batch Normalization to stabilize the learning process, allowing for higher learning rates (up to $0.1$) and faster convergence.

### Unified Pipeline (`multitask.py`)
The unified model is designed for robust inference. It includes a `forward` pass that:
- Automatically normalizes raw input tensors if not already normalized.
- Resizes inputs to $224 \times 224$ to maintain spatial consistency for the U-Net skip connections if not already resized.
- Scales Bounding Box and Segmentation outputs back to the original input resolution for accurate evaluation.

## Custom Components

- **`CustomDropout`**: An inverted dropout implementation that maintains activation scale during training, reducing the generalization gap.
- **`IoULoss`**: A differentiable loss function for localization that directly optimizes the geometric overlap.
- **`DiceLoss`**: Designed to handle class imbalance in segmentation, ensuring the model identifies the thin "Border" class of the pet trimaps.
