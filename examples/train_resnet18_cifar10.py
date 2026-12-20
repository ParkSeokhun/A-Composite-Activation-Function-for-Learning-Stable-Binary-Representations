"""Fine-tune a pretrained ResNet-18 on CIFAR-10 with HTAF.

The last ReLU of the network (layer4[1].relu) is replaced by HTAF, so the
final 512-d feature becomes binary (0/1) at inference time.

Usage:
    python examples/train_resnet18_cifar10.py --device cuda:0 --epochs 10
"""

import argparse
import os
import sys

import detectors  # noqa: F401  (registers "resnet18_cifar10" in timm)
import timm
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from htaf import HTAF  # noqa: E402


def get_loaders(data_root, batch_size, num_workers):
    transform = T.Compose([
        T.ToTensor(),
        T.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    train_set = torchvision.datasets.CIFAR10(data_root, train=True, download=True, transform=transform)
    test_set = torchvision.datasets.CIFAR10(data_root, train=False, download=True, transform=transform)
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, test_loader


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        correct += model(images).argmax(1).eq(labels).sum().item()
        total += labels.size(0)
    return 100.0 * correct / total


def main(args):
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    train_loader, test_loader = get_loaders(args.data_root, args.batch_size, args.num_workers)

    model = timm.create_model("resnet18_cifar10", pretrained=True)
    model.layer4[1].relu = HTAF(weight1=args.weight1, weight2=args.weight2)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch}", leave=False):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        acc = evaluate(model, test_loader, device)  # eval mode -> exact Heaviside
        print(f"Epoch [{epoch}/{args.epochs}] loss: {running_loss / len(train_loader):.4f}  test acc: {acc:.2f}%")

        if acc > best_acc:
            best_acc = acc
            if args.save_path:
                torch.save(model.state_dict(), args.save_path)

    print(f"Best test acc (binary features): {best_acc:.2f}%")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default="./data")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight1", type=float, default=3.0)
    p.add_argument("--weight2", type=float, default=8.0)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save_path", default="", help="optional path to save the best checkpoint")
    main(p.parse_args())
