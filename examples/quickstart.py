"""HTAF quickstart (CPU, ~10 seconds).

Trains a small MLP whose hidden layer uses HTAF on a toy 2-D problem.
At test time the hidden layer outputs exact 0/1 values (Heaviside).

    python examples/quickstart.py
"""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from htaf import HTAF  # noqa: E402

torch.manual_seed(0)


def make_data(n):
    # Two concentric rings: class 0 inside, class 1 outside.
    r = torch.cat([torch.rand(n // 2) * 1.0, 1.5 + torch.rand(n // 2) * 1.0])
    theta = torch.rand(n) * 2 * torch.pi
    x = torch.stack([r * torch.cos(theta), r * torch.sin(theta)], dim=1)
    y = torch.cat([torch.zeros(n // 2), torch.ones(n // 2)]).long()
    return x, y


x_train, y_train = make_data(2000)
x_test, y_test = make_data(1000)

model = nn.Sequential(
    nn.Linear(2, 64), nn.ReLU(),
    nn.Linear(64, 32), HTAF(weight1=3.0, weight2=8.0),  # binary bottleneck
    nn.Linear(32, 2),
)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
criterion = nn.CrossEntropyLoss()

for epoch in range(1, 201):
    model.train()  # HTAF = sigmoid(8 * tanh(3x)), smooth and differentiable
    optimizer.zero_grad()
    loss = criterion(model(x_train), y_train)
    loss.backward()
    optimizer.step()
    if epoch % 50 == 0:
        print(f"epoch {epoch:3d}  loss {loss.item():.4f}")

model.eval()  # HTAF = 1[x > 0], exact Heaviside
with torch.no_grad():
    hidden = model[:4](x_test)
    acc = (model(x_test).argmax(1) == y_test).float().mean().item()

print(f"\nunique hidden values at test time: {hidden.unique().tolist()}")
print(f"test accuracy with binary hidden features: {100 * acc:.1f}%")
