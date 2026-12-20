# HTAF

Official PyTorch implementation of **"<PAPER TITLE>"** (<VENUE YEAR>).

[[Paper]](<PAPER_LINK>)

## What is HTAF?

HTAF is a drop-in activation module that trains with a smooth surrogate and runs an exact Heaviside step at inference:

| Mode | Output |
|---|---|
| `model.train()` | `sigmoid(w2 * tanh(w1 * x))` |
| `model.eval()`  | `1[x > 0]` (binary) |

```python
from htaf import HTAF

act = HTAF(weight1=3.0, weight2=8.0)
model.layer4[1].relu = act   # replace any activation
```

## Installation

```bash
pip install -r requirements.txt
```

## Example: ResNet-18 on CIFAR-10

This example takes a ResNet-18 pretrained on CIFAR-10, replaces its last ReLU with HTAF, and fine-tunes it. Test accuracy is measured in eval mode, where the final 512-d features are binary.

```bash
python examples/train_resnet18_cifar10.py --device cuda:0 --epochs 10
```

| Model | Test Acc. (binary features) |
|---|---|
| ResNet-18 + HTAF (10 epochs) | ~94.6% |

## Citation

```bibtex
@inproceedings{<key>,
  title     = {<PAPER TITLE>},
  author    = {<AUTHORS>},
  booktitle = {<VENUE>},
  year      = {<YEAR>}
}
```
