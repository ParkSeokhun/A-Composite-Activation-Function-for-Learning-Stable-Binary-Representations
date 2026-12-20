import torch
import torch.nn as nn


class HTAF(nn.Module):
    """HTAF activation.

    Training: smooth surrogate  sigmoid(weight2 * tanh(weight1 * x))
    Inference: exact Heaviside step  1[x > 0]
    """

    def __init__(self, weight1: float = 3.0, weight2: float = 8.0):
        super().__init__()
        self.weight1 = weight1
        self.weight2 = weight2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            return torch.sigmoid(self.weight2 * torch.tanh(self.weight1 * x))
        return (x > 0).float()

    def extra_repr(self) -> str:
        return f"weight1={self.weight1}, weight2={self.weight2}"
