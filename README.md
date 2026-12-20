<div align="center">

# A Composite Activation Function for Learning Stable Binary Representations

**Seokhun Park, Choeun Kim, Kwanho Lee, Sehyun Park, Insung Kong, Yongdai Kim**

**NeurIPS 2026**

[![arXiv](https://img.shields.io/badge/arXiv-2605.11558-b31b1b.svg)](https://arxiv.org/abs/2605.11558)
[![NeurIPS](https://img.shields.io/badge/NeurIPS-2026-4b44ce.svg)](https://neurips.cc/virtual/2026/poster/148660)
[![PyTorch](https://img.shields.io/badge/PyTorch-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)

</div>

---

Official PyTorch implementation of **HTAF (Heavy-Tailed Activation Function)**, a smooth approximation of the Heaviside step function. HTAF lets networks with binary (0/1) activations train stably with ordinary gradient descent: no straight-through estimator, no special optimizer.

## How HTAF works

$$
\mathrm{HTAF}(x \mid \alpha_0, \alpha_1) = \sigma\big(\alpha_1 \tanh(\alpha_0 x)\big)
$$

| | Output |
|---|---|
| Training (`model.train()`) | $\sigma(\alpha_1 \tanh(\alpha_0 x))$: smooth, near-binary |
| Inference (`model.eval()`) | $\mathbb{1}[x > 0]$: exact Heaviside, strictly binary |

The gradient stays large around $x = 0$ and decays slowly in the tails, so it does not vanish the way a scaled sigmoid does.

<p align="center">
  <img src="assets/htaf_plots.png" width="100%">
</p>

<sub>(a) HTAF outputs for different α₁. (b) Gradient ratios as α₀ and α₁ vary. (c) Gradient ratio of HTAF to a scaled sigmoid in the tail region.</sub>

## Implicit Concept Bottleneck Models (ICBM)

Putting HTAF on the last layer of a feature extractor turns every feature into a binary *implicit concept*. Because the nodes turn out to be class-specific, an LLM can name each concept by comparing the classes that activate it with the classes that do not.

<p align="center">
  <img src="assets/icbm_overview.png" width="100%">
</p>

<p align="center">
  <img src="assets/cub_node135.png" width="75%"><br>
  <sub>CUB-200, node 135: activated images are woodland perching birds; non-activated images are terns and other aquatic birds.</sub>
</p>

## Installation

```bash
git clone https://github.com/ParkSeokhun/A-Composite-Activation-Function-for-Learning-Stable-Binary-Representations.git
cd A-Composite-Activation-Function-for-Learning-Stable-Binary-Representations
pip install -r requirements.txt
```

## Usage

HTAF is a drop-in `nn.Module`. Swap it in for any activation:

```python
from htaf import HTAF

act = HTAF(weight1=3.0, weight2=8.0)   # weight1 = α0, weight2 = α1

model.train()   # act(x) = sigmoid(8 * tanh(3x))
model.eval()    # act(x) = (x > 0).float()
```

## Examples

### 1. Quickstart (CPU)

A small MLP with an HTAF hidden layer on a toy 2-D dataset.

```bash
python examples/quickstart.py
```

```
epoch  50  loss 0.0026
epoch 100  loss 0.0013
epoch 150  loss 0.0009
epoch 200  loss 0.0006

unique hidden values at test time: [0.0, 1.0]
test accuracy with binary hidden features: 100.0%
```

### 2. ICBM: ResNet-18 on CIFAR-10

Takes a ResNet-18 pretrained on CIFAR-10, replaces its last ReLU with HTAF, and fine-tunes it. The 512-d feature becomes binary at test time.

```python
model = timm.create_model("resnet18_cifar10", pretrained=True)
model.layer4[1].relu = HTAF()
```

```bash
python examples/train_resnet18_cifar10.py --device cuda:0 --epochs 10
```

```
Epoch [1/10] loss: 0.0002  test acc: 94.55%
...
Epoch [10/10] loss: 0.0001  test acc: 94.66%
```

## Results

**ICBM:** average prediction accuracy (%) with and without HTAF at the final layer of the feature extractor (from the paper).
With binary features, accuracy stays comparable to the same backbone with continuous features.

| Dataset | ResNet + HTAF | ResNet | WideResNet + HTAF | WideResNet | ViT + HTAF | ViT |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CIFAR-10      | 94.6 | 94.6 | 96.1 | 95.7 | 96.6 | **96.7** |
| CIFAR-100     | 80.8 | 80.0 | 79.5 | 78.2 | **89.0** | 88.6 |
| CUB-200       | 74.8 | 74.5 | 77.3 | 77.5 | **88.5** | 87.1 |
| Tiny ImageNet | 72.2 | 72.1 | 85.4 | 85.7 | 86.6 | **86.7** |

**Heaviside networks:** test accuracy (%) for SNN (SEW-ResNet), BNN (Bi-Real Net), and DHN (WideResNet) (from the paper).

| Model | Dataset | HTAF | STE | Scaled Sigmoid |
|---|---|:-:|:-:|:-:|
| SNN | CIFAR-10  | 91.0 | **91.2** | 90.6 |
| SNN | CIFAR-100 | **66.9** | 63.9 | 66.2 |
| BNN | CIFAR-10  | **75.8** | 75.3 | 60.6 |
| BNN | CIFAR-100 | **46.1** | 45.2 | 31.3 |
| DHN | CIFAR-10  | **88.6** | 83.3 | 74.5 |
| DHN | CIFAR-100 | **57.6** | 56.7 | 45.6 |

## Repository structure

```
├── htaf.py                            # HTAF module
├── examples/
│   ├── quickstart.py                  # toy example, runs on CPU
│   └── train_resnet18_cifar10.py      # ICBM with ResNet-18 on CIFAR-10
├── assets/                            # figures from the paper
└── requirements.txt
```

## Citation

```bibtex
@inproceedings{park2026htaf,
  title     = {A Composite Activation Function for Learning Stable Binary Representations},
  author    = {Park, Seokhun and Kim, Choeun and Lee, Kwanho and Park, Sehyun and Kong, Insung and Kim, Yongdai},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```
