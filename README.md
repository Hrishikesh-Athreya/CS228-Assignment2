# CS 228 Assignment 2

This project implements a clean-label poisoning attack on a four-class CIFAR-10 subset, following the assignment prompt.

The default implementation uses the canonical CIFAR-10 dataset through torchvision:

```python
from torchvision.datasets import CIFAR10

train = CIFAR10(root="data", train=True, download=True)
test = CIFAR10(root="data", train=False, download=True)
```

The dataset is only downloaded when you run the experiment script.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The script also still supports `--data-source kaggle` and `--data-source local`, but the default `torchvision` source is preferred because it provides the standard labeled train/test CIFAR-10 splits.

## Run

Default run:

```bash
python clean_label_poison_cifar10.py
```

Faster smoke run for checking the pipeline:

```bash
python clean_label_poison_cifar10.py \
  --images-per-class 80 \
  --val-per-class 20 \
  --test-images-per-class 50 \
  --clean-epochs 2 \
  --poisoned-epochs 2 \
  --poison-iters 20 \
  --snapshot-every 5
```

Higher-effort run for the final submission:

```bash
python clean_label_poison_cifar10.py \
  --images-per-class 500 \
  --val-per-class 100 \
  --test-images-per-class 250 \
  --clean-epochs 12 \
  --poisoned-epochs 12 \
  --poison-iters 200
```

The default classes are `airplane`, `automobile`, `cat`, and `dog`, with `cat` as the target class and `dog` as the base class. You can change them:

```bash
python clean_label_poison_cifar10.py \
  --classes airplane automobile bird cat \
  --target-class bird \
  --base-class automobile
```

By default, the script reserves a target-class candidate pool and then selects 10 held-out targets that the clean model classifies correctly. This makes the baseline verification step in the assignment explicit and reproducible.

## Outputs

Each run creates a timestamped folder under `outputs/` containing:

- `report.md`: the brief report with metrics, target predictions, discussion, and embedded plots.
- `report.tex` and `report.pdf`: LaTeX report source and compiled PDF when `pdflatex` is available.
- `metrics.json`: all numeric results, predictions, confusion matrices, and per-class reports.
- `poison_evolution.png`: poison images over optimization iterations.
- `final_poisons.png`: final poison images.
- `target_base_poison_triplets.png`: target, base, and final poison image for each pair.
- `accuracy_comparison.png`: before/after overall and per-class accuracy.
- `training_curves.png`: clean and poisoned training curves.
- `poison_feature_losses.png`: feature-collision loss during poison generation.
- `held_out_targets.png` and `base_images.png`: the selected target and base images.

Submit `clean_label_poison_cifar10.py` plus the generated `outputs/run_*/report.pdf` and figures for the assignment.

## Notes

The attack is stochastic. If few or no targets flip to the base class, try increasing `--poison-iters`, `--poison-epsilon`, or `--poisoned-epochs`. A larger poison radius tends to make attacks stronger but more visibly changes the base image.
