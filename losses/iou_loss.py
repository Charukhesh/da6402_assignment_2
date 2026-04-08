import torch
import torch.nn as nn

class IoULoss(nn.Module):
    """IoU loss for bounding box regression."""

    def __init__(self, eps: float = 1e-6, reduction: str = "mean"):
        """
        Initialize the IoULoss module.
        Args:
            eps: Small value to avoid division by zero.
            reduction: Specifies the reduction to apply to the output: 'mean' | 'sum'.
        """
        super().__init__()
        if reduction not in {"none", "mean", "sum"}:
            raise ValueError(f"reduction must be one of {{'none', 'mean', 'sum'}}, got {reduction}")
        
        self.eps = eps
        self.reduction = reduction

    def forward(self, pred_boxes: torch.Tensor, target_boxes: torch.Tensor) -> torch.Tensor:
        """Compute IoU loss between predicted and target bounding boxes.
        Args:
            pred_boxes: [B, 4] predicted boxes in (x_center, y_center, width, height) format.
            target_boxes: [B, 4] target boxes in (x_center, y_center, width, height) format.
        """
        # Convert (cx, cy, w, h) -> (x1, y1, x2, y2)
        # Using [..., 0:1] keeps the dimensions consistent for vectorized subtraction
        p_cx, p_cy, p_w, p_h = pred_boxes.unbind(-1)
        t_cx, t_cy, t_w, t_h = target_boxes.unbind(-1)

        p_x1, p_y1 = p_cx - p_w / 2, p_cy - p_h / 2
        p_x2, p_y2 = p_cx + p_w / 2, p_cy + p_h / 2

        t_x1, t_y1 = t_cx - t_w / 2, t_cy - t_h / 2
        t_x2, t_y2 = t_cx + t_w / 2, t_cy + t_h / 2

        # Intersection coordinates
        inter_x1 = torch.max(p_x1, t_x1)
        inter_y1 = torch.max(p_y1, t_y1)
        inter_x2 = torch.min(p_x2, t_x2)
        inter_y2 = torch.min(p_y2, t_y2)

        # Intersection Area
        inter_w = (inter_x2 - inter_x1).clamp(min=0)
        inter_h = (inter_y2 - inter_y1).clamp(min=0)
        intersection = inter_w * inter_h

        # Union Area
        area_pred = p_w * p_h
        area_target = t_w * t_h
        union = area_pred + area_target - intersection

        # IoU calculation
        iou = intersection / (union + self.eps)
        loss = 1 - iou

        # Apply reduction
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else: # reduction == "none"
            return loss