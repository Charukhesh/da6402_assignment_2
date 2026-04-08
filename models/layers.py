import torch
import torch.nn as nn

class CustomDropout(nn.Module):
    def __init__(self, p: float = 0.5):
        """
        Custom Dropout layer inheriting from torch.nn.Module.
        Args:
            p (float): Probability of an element to be zeroed. Default: 0.5
        """
        super(CustomDropout, self).__init__()
        if p < 0 or p >= 1:
            raise ValueError(f"Dropout probability p must be in [0, 1), got {p}")
        self.p = p

    def forward(self, x):
        # Only apply dropout during training mode
        if not self.training or self.p == 0:
            return x
        
        # Create a binary mask using the Bernoulli distribution
        # torch.rand_like generates values in [0, 1). 
        # Elements > p will be 1 (kept), elements <= p will be 0 (dropped).
        keep_prob = 1 - self.p
        mask = (torch.rand_like(x) > self.p).float()
        
        # Apply Inverted Dropout scaling
        # We divide by (1-p) so that the expected value of activations 
        # remains the same during both training and inference.
        return (x * mask) / keep_prob
