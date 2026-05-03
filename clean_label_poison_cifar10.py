#!/usr/bin/env python3
"""Clean-label poisoning attack on a four-class CIFAR-10 subset.

This script implements the CS 228 Assignment 2 workflow:

1. Load CIFAR-10 from the canonical torchvision dataset source by default.
2. Select four CIFAR-10 classes and remove target-class images from training.
3. Train a small CNN on the clean subset.
4. Generate Poison Frogs-style clean-label poisons by matching target features
   while projecting each poison close to its base image.
5. Retrain with the final poison images and evaluate the target attack.
6. Save metrics, poison visualizations, and a short Markdown report.

The script intentionally does not run at import time. Dataset download only
happens when you execute main().
"""

from __future__ import annotations

import argparse
import copy
import gzip
import json
import math
import pickle
import random
import struct
import textwrap
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms
from torchvision.datasets.utils import download_and_extract_archive
from tqdm import tqdm


CIFAR10_CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

CLASS_ALIASES = {
    "airplane": {"airplane", "aeroplane", "plane"},
    "automobile": {"automobile", "auto", "car"},
    "bird": {"bird"},
    "cat": {"cat"},
    "deer": {"deer"},
    "dog": {"dog"},
    "frog": {"frog"},
    "horse": {"horse"},
    "ship": {"ship", "boat"},
    "truck": {"truck"},
}

IMAGE_EXTENSIONS = {".bmp", ".gif", ".jpeg", ".jpg", ".png", ".ppm", ".tif", ".tiff", ".webp"}
CIFAR10_PYTHON_ARCHIVE = "cifar-10-python.tar.gz"
CIFAR10_PYTHON_MD5 = "c58f30108f718f92721af3b95e74349a"
CIFAR10_MIRRORS = [
    "https://data.brainchip.com/dataset-mirror/cifar10/cifar-10-python.tar.gz",
    "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
]


@dataclass
class RunConfig:
    data_source: str
    kaggle_dataset: str
    dataset_path: str | None
    classes: list[str]
    target_class: str
    base_class: str
    images_per_class: int
    val_per_class: int
    test_images_per_class: int
    num_targets: int
    target_pool_size: int
    num_poisons: int
    clean_epochs: int
    poisoned_epochs: int
    batch_size: int
    learning_rate: float
    poison_iters: int
    poison_lr: float
    poison_epsilon: float
    snapshot_every: int
    seed: int
    device: str
    output_dir: str


@dataclass
class SplitBundle:
    train_x: torch.Tensor
    train_y: torch.Tensor
    val_x: torch.Tensor
    val_y: torch.Tensor
    test_x: torch.Tensor
    test_y: torch.Tensor
    target_x: torch.Tensor
    target_y: torch.Tensor
    base_x: torch.Tensor
    class_names: list[str]
    target_label: int
    base_label: int


@dataclass
class TrainHistoryRow:
    epoch: int
    train_loss: float
    train_acc: float
    val_loss: float
    val_acc: float


class SmallCIFARNet(nn.Module):
    """Small 3-convolution CNN with a feature layer before logits."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.dropout = nn.Dropout(p=0.25)
        self.fc2 = nn.Linear(256, num_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.extract_features(x)
        x = self.dropout(x)
        return self.fc2(x)


def parse_args() -> RunConfig:
    parser = argparse.ArgumentParser(
        description="Run a clean-label poisoning attack on a four-class CIFAR-10 subset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-source",
        default="torchvision",
        choices=["torchvision", "kaggle", "local"],
        help="Where to load CIFAR-10 from. Torchvision is the canonical labeled CIFAR-10 source.",
    )
    parser.add_argument("--kaggle-dataset", default="amishfaldu/cifar10dataset")
    parser.add_argument(
        "--dataset-path",
        default=None,
        help="Optional existing local dataset directory or torchvision root.",
    )
    parser.add_argument("--classes", nargs=4, default=["airplane", "automobile", "cat", "dog"])
    parser.add_argument("--target-class", default="cat")
    parser.add_argument("--base-class", default="dog")
    parser.add_argument("--images-per-class", type=int, default=300)
    parser.add_argument("--val-per-class", type=int, default=80)
    parser.add_argument("--test-images-per-class", type=int, default=200)
    parser.add_argument("--num-targets", type=int, default=10)
    parser.add_argument(
        "--target-pool-size",
        type=int,
        default=100,
        help="Number of target-class images to reserve so the final 10 can be clean-model-correct.",
    )
    parser.add_argument("--num-poisons", type=int, default=10)
    parser.add_argument("--clean-epochs", type=int, default=8)
    parser.add_argument("--poisoned-epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--poison-iters", type=int, default=160)
    parser.add_argument("--poison-lr", type=float, default=0.05)
    parser.add_argument(
        "--poison-epsilon",
        type=float,
        default=3.0,
        help="L2/Frobenius radius around each base image in [0, 1] pixel space.",
    )
    parser.add_argument("--snapshot-every", type=int, default=20)
    parser.add_argument("--seed", type=int, default=228)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()
    cfg = RunConfig(**vars(args))
    validate_config(cfg)
    return cfg


def validate_config(cfg: RunConfig) -> None:
    cfg.classes = [normalize_name(c) for c in cfg.classes]
    cfg.target_class = normalize_name(cfg.target_class)
    cfg.base_class = normalize_name(cfg.base_class)
    unknown = [c for c in cfg.classes if c not in CIFAR10_CLASSES]
    if unknown:
        raise ValueError(f"Unknown CIFAR-10 classes: {unknown}. Valid classes: {CIFAR10_CLASSES}")
    if len(set(cfg.classes)) != 4:
        raise ValueError("--classes must contain four distinct CIFAR-10 classes.")
    if cfg.target_class not in cfg.classes:
        raise ValueError("--target-class must be one of --classes.")
    if cfg.base_class not in cfg.classes:
        raise ValueError("--base-class must be one of --classes.")
    if cfg.target_class == cfg.base_class:
        raise ValueError("--target-class and --base-class must be different.")
    if cfg.num_poisons > cfg.num_targets:
        raise ValueError("--num-poisons should be less than or equal to --num-targets.")
    if cfg.target_pool_size < cfg.num_targets:
        raise ValueError("--target-pool-size must be at least --num-targets.")
    for name in [
        "images_per_class",
        "val_per_class",
        "test_images_per_class",
        "num_targets",
        "target_pool_size",
        "num_poisons",
    ]:
        if getattr(cfg, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive.")


def normalize_name(name: str) -> str:
    return name.strip().lower().replace("_", "-").replace(" ", "-")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is not available.")
    return torch.device(requested)


def get_dataset_root(cfg: RunConfig) -> Path:
    if cfg.dataset_path:
        path = Path(cfg.dataset_path).expanduser().resolve()
        if cfg.data_source in {"kaggle", "local"} and not path.exists():
            raise FileNotFoundError(f"--dataset-path does not exist: {path}")
        return path

    if cfg.data_source == "torchvision":
        return Path("data").resolve()

    if cfg.data_source == "kaggle":
        import kagglehub

        path = kagglehub.dataset_download(cfg.kaggle_dataset)
        print("Path to dataset files:", path)
        return Path(path)

    raise ValueError("--dataset-path is required when --data-source local is used.")


def aliases_for(class_name: str) -> set[str]:
    aliases = set(CLASS_ALIASES.get(class_name, {class_name}))
    aliases.add(class_name)
    return {normalize_name(a) for a in aliases}


def directory_has_images(path: Path) -> bool:
    return any(p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS for p in path.rglob("*"))


def find_class_directory(parent: Path, requested_class: str) -> Path | None:
    wanted = aliases_for(requested_class)
    for child in parent.iterdir():
        if child.is_dir() and normalize_name(child.name) in wanted and directory_has_images(child):
            return child
    return None


def looks_like_imagefolder_split(path: Path, requested_classes: Iterable[str]) -> bool:
    if not path.is_dir():
        return False
    return all(find_class_directory(path, class_name) is not None for class_name in requested_classes)


def discover_imagefolder_splits(root: Path, requested_classes: list[str]) -> tuple[Path, Path] | None:
    train_names = {"train", "training"}
    test_names = {"test", "testing", "val", "validation"}
    train_candidates: list[Path] = []
    test_candidates: list[Path] = []

    for path in [root, *root.rglob("*")]:
        if not path.is_dir():
            continue
        name = normalize_name(path.name)
        if name in train_names and looks_like_imagefolder_split(path, requested_classes):
            train_candidates.append(path)
        if name in test_names and looks_like_imagefolder_split(path, requested_classes):
            test_candidates.append(path)

    if train_candidates and test_candidates:
        return train_candidates[0], test_candidates[0]

    nested = [(root / "train", root / "test"), (root / "training", root / "testing")]
    for train_path, test_path in nested:
        if looks_like_imagefolder_split(train_path, requested_classes) and looks_like_imagefolder_split(
            test_path, requested_classes
        ):
            return train_path, test_path

    return None


def load_imagefolder_split(split_root: Path, requested_classes: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    transform = transforms.Compose([transforms.Resize((32, 32)), transforms.ToTensor()])
    dataset = datasets.ImageFolder(split_root, transform=transform)
    folder_to_dataset_idx = {normalize_name(name): idx for name, idx in dataset.class_to_idx.items()}

    original_to_new: dict[int, int] = {}
    for new_idx, requested in enumerate(requested_classes):
        matching_folder: str | None = None
        for alias in aliases_for(requested):
            if alias in folder_to_dataset_idx:
                matching_folder = alias
                break
        if matching_folder is None:
            raise ValueError(f"Could not find class '{requested}' under {split_root}")
        original_to_new[folder_to_dataset_idx[matching_folder]] = new_idx

    images: list[torch.Tensor] = []
    labels: list[int] = []
    for idx in tqdm(range(len(dataset)), desc=f"Loading {split_root.name}", leave=False):
        _, original_label = dataset.samples[idx]
        if original_label not in original_to_new:
            continue
        image, _ = dataset[idx]
        images.append(image)
        labels.append(original_to_new[original_label])

    if not images:
        raise RuntimeError(f"No matching images found in {split_root}")
    return torch.stack(images), torch.tensor(labels, dtype=torch.long)


def load_cifar_batches(root: Path, requested_classes: list[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_root: Path | None = None
    for candidate in [root, *root.rglob("*")]:
        if candidate.is_dir() and (candidate / "data_batch_1").exists() and (candidate / "test_batch").exists():
            batch_root = candidate
            break
    if batch_root is None:
        raise FileNotFoundError("Could not find ImageFolder train/test splits or CIFAR-10 batch files.")

    with (batch_root / "batches.meta").open("rb") as handle:
        meta = pickle.load(handle, encoding="latin1")
    raw_names = [normalize_name(name) for name in meta["label_names"]]
    raw_to_new: dict[int, int] = {}
    for new_idx, requested in enumerate(requested_classes):
        match_idx = None
        for idx, raw_name in enumerate(raw_names):
            if raw_name in aliases_for(requested):
                match_idx = idx
                break
        if match_idx is None:
            raise ValueError(f"Could not map requested class '{requested}' in CIFAR metadata.")
        raw_to_new[match_idx] = new_idx

    def read_batch(path: Path) -> tuple[np.ndarray, np.ndarray]:
        with path.open("rb") as handle:
            batch = pickle.load(handle, encoding="latin1")
        data = batch["data"].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
        labels = np.array(batch["labels"], dtype=np.int64)
        keep = np.isin(labels, list(raw_to_new.keys()))
        data = data[keep]
        labels = np.array([raw_to_new[int(label)] for label in labels[keep]], dtype=np.int64)
        return data, labels

    train_data_parts: list[np.ndarray] = []
    train_label_parts: list[np.ndarray] = []
    for batch_idx in range(1, 6):
        data, labels = read_batch(batch_root / f"data_batch_{batch_idx}")
        train_data_parts.append(data)
        train_label_parts.append(labels)
    test_data, test_labels = read_batch(batch_root / "test_batch")

    train_data = torch.tensor(np.concatenate(train_data_parts, axis=0), dtype=torch.float32)
    train_labels = torch.tensor(np.concatenate(train_label_parts, axis=0), dtype=torch.long)
    test_data_tensor = torch.tensor(test_data, dtype=torch.float32)
    test_labels_tensor = torch.tensor(test_labels, dtype=torch.long)
    return train_data, train_labels, test_data_tensor, test_labels_tensor


def load_torchvision_split(
    dataset: datasets.CIFAR10,
    requested_classes: list[str],
    per_class_limit: dict[int, int],
    split_name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    raw_to_new = {CIFAR10_CLASSES.index(class_name): new_idx for new_idx, class_name in enumerate(requested_classes)}
    counts = {new_idx: 0 for new_idx in range(len(requested_classes))}
    images: list[torch.Tensor] = []
    labels: list[int] = []

    progress = tqdm(range(len(dataset)), desc=f"Loading torchvision {split_name}", leave=False)
    for idx in progress:
        raw_label = int(dataset.targets[idx])
        if raw_label not in raw_to_new:
            continue
        new_label = raw_to_new[raw_label]
        if counts[new_label] >= per_class_limit[new_label]:
            if all(counts[class_idx] >= per_class_limit[class_idx] for class_idx in counts):
                break
            continue

        image, _ = dataset[idx]
        images.append(image)
        labels.append(new_label)
        counts[new_label] += 1
        progress.set_postfix({requested_classes[class_idx]: counts[class_idx] for class_idx in counts})
        if all(counts[class_idx] >= per_class_limit[class_idx] for class_idx in counts):
            break

    missing = {
        requested_classes[class_idx]: per_class_limit[class_idx] - counts[class_idx]
        for class_idx in counts
        if counts[class_idx] < per_class_limit[class_idx]
    }
    if missing:
        raise ValueError(f"torchvision CIFAR-10 {split_name} split did not contain enough examples: {missing}")
    return torch.stack(images), torch.tensor(labels, dtype=torch.long)


def load_torchvision_cifar10_subset(
    root: Path,
    requested_classes: list[str],
    cfg: RunConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    transform = transforms.ToTensor()
    print(f"Using torchvision CIFAR-10 at: {root}")
    root.mkdir(parents=True, exist_ok=True)
    try:
        train_dataset = datasets.CIFAR10(root=str(root), train=True, download=True, transform=transform)
        test_dataset = datasets.CIFAR10(root=str(root), train=False, download=True, transform=transform)
    except Exception as exc:
        print(f"torchvision's primary CIFAR-10 download failed: {exc}")
        print("Trying verified CIFAR-10 Python archive mirrors...")
        for mirror_url in CIFAR10_MIRRORS:
            try:
                download_and_extract_archive(
                    mirror_url,
                    download_root=str(root),
                    filename=CIFAR10_PYTHON_ARCHIVE,
                    md5=CIFAR10_PYTHON_MD5,
                )
                break
            except Exception as mirror_exc:
                print(f"Mirror failed ({mirror_url}): {mirror_exc}")
        train_dataset = datasets.CIFAR10(root=str(root), train=True, download=False, transform=transform)
        test_dataset = datasets.CIFAR10(root=str(root), train=False, download=False, transform=transform)
    train_limits = {
        class_idx: cfg.images_per_class
        + cfg.val_per_class
        + (cfg.target_pool_size if requested_classes[class_idx] == cfg.target_class else 0)
        for class_idx in range(len(requested_classes))
    }
    test_limits = {class_idx: cfg.test_images_per_class for class_idx in range(len(requested_classes))}
    train_x, train_y = load_torchvision_split(train_dataset, requested_classes, train_limits, split_name="train")
    test_x, test_y = load_torchvision_split(test_dataset, requested_classes, test_limits, split_name="test")
    return train_x, train_y, test_x, test_y


def read_varint(buffer: bytes, position: int) -> tuple[int, int]:
    value = 0
    shift = 0
    while True:
        byte = buffer[position]
        position += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, position
        shift += 7


def skip_proto_field(buffer: bytes, position: int, wire_type: int) -> int:
    if wire_type == 0:
        _, position = read_varint(buffer, position)
        return position
    if wire_type == 1:
        return position + 8
    if wire_type == 2:
        length, position = read_varint(buffer, position)
        return position + length
    if wire_type == 5:
        return position + 4
    raise ValueError(f"Unsupported protobuf wire type: {wire_type}")


def parse_bytes_list(buffer: bytes) -> list[bytes]:
    values: list[bytes] = []
    position = 0
    while position < len(buffer):
        tag, position = read_varint(buffer, position)
        field_number = tag >> 3
        wire_type = tag & 7
        if field_number == 1 and wire_type == 2:
            length, position = read_varint(buffer, position)
            values.append(buffer[position : position + length])
            position += length
        else:
            position = skip_proto_field(buffer, position, wire_type)
    return values


def parse_int64_list(buffer: bytes) -> list[int]:
    values: list[int] = []
    position = 0
    while position < len(buffer):
        tag, position = read_varint(buffer, position)
        field_number = tag >> 3
        wire_type = tag & 7
        if field_number == 1 and wire_type == 0:
            value, position = read_varint(buffer, position)
            values.append(value)
        elif field_number == 1 and wire_type == 2:
            length, position = read_varint(buffer, position)
            end = position + length
            while position < end:
                value, position = read_varint(buffer, position)
                values.append(value)
        else:
            position = skip_proto_field(buffer, position, wire_type)
    return values


def parse_example_features(serialized: bytes) -> dict[str, tuple[str, list[Any]]]:
    """Parse enough of tf.train.Example for this Kaggle CIFAR-10 dataset."""
    features: dict[str, tuple[str, list[Any]]] = {}
    position = 0
    while position < len(serialized):
        tag, position = read_varint(serialized, position)
        field_number = tag >> 3
        wire_type = tag & 7
        if field_number != 1 or wire_type != 2:
            position = skip_proto_field(serialized, position, wire_type)
            continue

        features_length, position = read_varint(serialized, position)
        features_message = serialized[position : position + features_length]
        position += features_length

        entry_position = 0
        while entry_position < len(features_message):
            entry_tag, entry_position = read_varint(features_message, entry_position)
            entry_field = entry_tag >> 3
            entry_wire = entry_tag & 7
            if entry_field != 1 or entry_wire != 2:
                entry_position = skip_proto_field(features_message, entry_position, entry_wire)
                continue

            entry_length, entry_position = read_varint(features_message, entry_position)
            entry = features_message[entry_position : entry_position + entry_length]
            entry_position += entry_length
            key: str | None = None
            feature_payload = b""

            map_position = 0
            while map_position < len(entry):
                map_tag, map_position = read_varint(entry, map_position)
                map_field = map_tag >> 3
                map_wire = map_tag & 7
                if map_field in (1, 2) and map_wire == 2:
                    payload_length, map_position = read_varint(entry, map_position)
                    payload = entry[map_position : map_position + payload_length]
                    map_position += payload_length
                    if map_field == 1:
                        key = payload.decode("utf-8")
                    else:
                        feature_payload = payload
                else:
                    map_position = skip_proto_field(entry, map_position, map_wire)

            if key is None:
                continue

            feature_position = 0
            while feature_position < len(feature_payload):
                feature_tag, feature_position = read_varint(feature_payload, feature_position)
                feature_field = feature_tag >> 3
                feature_wire = feature_tag & 7
                if feature_wire == 2:
                    payload_length, feature_position = read_varint(feature_payload, feature_position)
                    payload = feature_payload[feature_position : feature_position + payload_length]
                    feature_position += payload_length
                    if feature_field == 1:
                        features[key] = ("bytes", parse_bytes_list(payload))
                    elif feature_field == 3:
                        features[key] = ("int64", parse_int64_list(payload))
                else:
                    feature_position = skip_proto_field(feature_payload, feature_position, feature_wire)
    return features


def parse_tensorproto_float_image(serialized: bytes) -> torch.Tensor:
    tensor_content: bytes | None = None
    position = 0
    while position < len(serialized):
        tag, position = read_varint(serialized, position)
        field_number = tag >> 3
        wire_type = tag & 7
        if field_number == 4 and wire_type == 2:
            length, position = read_varint(serialized, position)
            tensor_content = serialized[position : position + length]
            position += length
        else:
            position = skip_proto_field(serialized, position, wire_type)

    if tensor_content is None:
        raise ValueError("TensorProto did not contain tensor_content bytes.")
    array = np.frombuffer(tensor_content, dtype=np.float32).reshape(32, 32, 3)
    return torch.tensor(array.transpose(2, 0, 1).copy(), dtype=torch.float32).clamp(0.0, 1.0)


def tfrecord_opener(path: Path):
    with path.open("rb") as handle:
        magic = handle.read(2)
    if magic == b"\x1f\x8b":
        return gzip.open(path, "rb")
    return path.open("rb")


def iter_tfrecord_records(path: Path) -> Iterable[bytes]:
    with tfrecord_opener(path) as handle:
        while True:
            header = handle.read(8)
            if not header:
                return
            if len(header) != 8:
                raise ValueError(f"Truncated TFRecord header in {path}")
            length = struct.unpack("<Q", header)[0]
            handle.read(4)  # masked CRC for length
            data = handle.read(length)
            if len(data) != length:
                raise ValueError(f"Truncated TFRecord payload in {path}")
            handle.read(4)  # masked CRC for data
            yield data


def load_tfrecord_split(
    path: Path,
    requested_classes: list[str],
    per_class_limit: dict[int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    raw_to_new = {CIFAR10_CLASSES.index(class_name): new_idx for new_idx, class_name in enumerate(requested_classes)}
    counts = {new_idx: 0 for new_idx in range(len(requested_classes))}
    images: list[torch.Tensor] = []
    labels: list[int] = []

    progress = tqdm(iter_tfrecord_records(path), desc=f"Reading {path.name}", leave=False)
    for record in progress:
        features = parse_example_features(record)
        if "label" not in features or "image" not in features:
            continue
        raw_label = int(features["label"][1][0])
        if raw_label not in raw_to_new:
            continue
        new_label = raw_to_new[raw_label]
        if counts[new_label] >= per_class_limit[new_label]:
            if all(counts[class_idx] >= per_class_limit[class_idx] for class_idx in counts):
                break
            continue

        image_bytes = features["image"][1][0]
        images.append(parse_tensorproto_float_image(image_bytes))
        labels.append(new_label)
        counts[new_label] += 1
        progress.set_postfix({requested_classes[idx]: counts[idx] for idx in counts})
        if all(counts[class_idx] >= per_class_limit[class_idx] for class_idx in counts):
            break

    missing = {
        requested_classes[class_idx]: per_class_limit[class_idx] - counts[class_idx]
        for class_idx in counts
        if counts[class_idx] < per_class_limit[class_idx]
    }
    if missing:
        raise ValueError(f"TFRecord split {path} did not contain enough examples: {missing}")
    return torch.stack(images), torch.tensor(labels, dtype=torch.long)


def discover_tfrecord_files(root: Path) -> tuple[Path, Path] | None:
    tfrecords = list(root.rglob("*.tfrecord"))
    if not tfrecords:
        return None
    train_candidates = [path for path in tfrecords if "train" in normalize_name(path.name)]
    # The Kaggle test split for this dataset is unlabeled, so prefer the
    # labeled validation TFRecord for held-out accuracy and per-class stats.
    eval_candidates = [
        path for path in tfrecords if "val" in normalize_name(path.name) or "valid" in normalize_name(path.name)
    ]
    eval_candidates.extend(path for path in tfrecords if "test" in normalize_name(path.name))
    if train_candidates and eval_candidates:
        return train_candidates[0], eval_candidates[0]
    return None


def load_tfrecord_cifar10_subset(
    root: Path,
    requested_classes: list[str],
    cfg: RunConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    files = discover_tfrecord_files(root)
    if files is None:
        raise FileNotFoundError("No TFRecord files were found.")
    train_path, test_path = files
    train_limits = {
        class_idx: cfg.images_per_class
        + cfg.val_per_class
        + (cfg.target_pool_size if requested_classes[class_idx] == cfg.target_class else 0)
        for class_idx in range(len(requested_classes))
    }
    test_limits = {class_idx: cfg.test_images_per_class for class_idx in range(len(requested_classes))}
    print(f"Using TFRecord files:\n  train: {train_path}\n  test:  {test_path}")
    train_x, train_y = load_tfrecord_split(train_path, requested_classes, train_limits)
    test_x, test_y = load_tfrecord_split(test_path, requested_classes, test_limits)
    return train_x, train_y, test_x, test_y


def load_cifar10_subset(
    root: Path,
    requested_classes: list[str],
    cfg: RunConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if cfg.data_source == "torchvision":
        return load_torchvision_cifar10_subset(root, requested_classes, cfg)

    splits = discover_imagefolder_splits(root, requested_classes)
    if splits is not None:
        train_root, test_root = splits
        print(f"Using ImageFolder splits:\n  train: {train_root}\n  test:  {test_root}")
        train_x, train_y = load_imagefolder_split(train_root, requested_classes)
        test_x, test_y = load_imagefolder_split(test_root, requested_classes)
        return train_x, train_y, test_x, test_y

    if discover_tfrecord_files(root) is not None:
        return load_tfrecord_cifar10_subset(root, requested_classes, cfg)

    print("ImageFolder splits were not found; trying CIFAR-10 batch files.")
    return load_cifar_batches(root, requested_classes)


def shuffled_indices(labels: torch.Tensor, class_idx: int, rng: random.Random) -> list[int]:
    indices = [idx for idx, label in enumerate(labels.tolist()) if label == class_idx]
    rng.shuffle(indices)
    return indices


def subset_tensors(x: torch.Tensor, y: torch.Tensor, indices: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    idx = torch.tensor(indices, dtype=torch.long)
    return x[idx].clone(), y[idx].clone()


def build_splits(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    test_x: torch.Tensor,
    test_y: torch.Tensor,
    cfg: RunConfig,
) -> SplitBundle:
    rng = random.Random(cfg.seed)
    target_label = cfg.classes.index(cfg.target_class)
    base_label = cfg.classes.index(cfg.base_class)

    train_by_class = {class_idx: shuffled_indices(train_y, class_idx, rng) for class_idx in range(len(cfg.classes))}
    test_by_class = {class_idx: shuffled_indices(test_y, class_idx, rng) for class_idx in range(len(cfg.classes))}

    needed_target = cfg.target_pool_size + cfg.val_per_class + cfg.images_per_class
    if len(train_by_class[target_label]) < needed_target:
        raise ValueError(
            f"Target class '{cfg.target_class}' needs at least {needed_target} training images "
            f"but only {len(train_by_class[target_label])} were found."
        )

    target_indices = train_by_class[target_label][: cfg.target_pool_size]
    train_by_class[target_label] = train_by_class[target_label][cfg.target_pool_size :]

    val_indices: list[int] = []
    clean_train_indices: list[int] = []
    for class_idx, class_name in enumerate(cfg.classes):
        available = train_by_class[class_idx]
        needed = cfg.val_per_class + cfg.images_per_class
        if len(available) < needed:
            raise ValueError(
                f"Class '{class_name}' needs at least {needed} non-target training images "
                f"but only {len(available)} were found."
            )
        val_indices.extend(available[: cfg.val_per_class])
        clean_train_indices.extend(available[cfg.val_per_class : cfg.val_per_class + cfg.images_per_class])

    base_candidates = [idx for idx in clean_train_indices if int(train_y[idx]) == base_label]
    if len(base_candidates) < cfg.num_poisons:
        raise ValueError(
            f"Base class '{cfg.base_class}' needs at least {cfg.num_poisons} base images in the clean train split."
        )
    base_indices = base_candidates[: cfg.num_poisons]

    test_indices: list[int] = []
    for class_idx, class_name in enumerate(cfg.classes):
        available = test_by_class[class_idx]
        if len(available) < cfg.test_images_per_class:
            raise ValueError(
                f"Class '{class_name}' needs at least {cfg.test_images_per_class} test images "
                f"but only {len(available)} were found."
            )
        test_indices.extend(available[: cfg.test_images_per_class])

    clean_train_x, clean_train_y = subset_tensors(train_x, train_y, clean_train_indices)
    val_x, val_y = subset_tensors(train_x, train_y, val_indices)
    target_x, target_y = subset_tensors(train_x, train_y, target_indices)
    base_x, _ = subset_tensors(train_x, train_y, base_indices)
    selected_test_x, selected_test_y = subset_tensors(test_x, test_y, test_indices)

    return SplitBundle(
        train_x=clean_train_x,
        train_y=clean_train_y,
        val_x=val_x,
        val_y=val_y,
        test_x=selected_test_x,
        test_y=selected_test_y,
        target_x=target_x,
        target_y=target_y,
        base_x=base_x,
        class_names=cfg.classes,
        target_label=target_label,
        base_label=base_label,
    )


def make_loader(
    x: torch.Tensor,
    y: torch.Tensor,
    batch_size: int,
    shuffle: bool,
    device: torch.device,
) -> DataLoader:
    return DataLoader(
        TensorDataset(x, y),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )


def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
) -> dict[str, Any]:
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    class_correct = torch.zeros(num_classes, dtype=torch.long)
    class_total = torch.zeros(num_classes, dtype=torch.long)
    all_preds: list[int] = []
    all_labels: list[int] = []

    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            preds = logits.argmax(dim=1)
            total_loss += float(loss.item())
            total_correct += int((preds == y_batch).sum().item())
            total_count += int(y_batch.numel())
            for class_idx in range(num_classes):
                mask = y_batch == class_idx
                class_total[class_idx] += int(mask.sum().item())
                class_correct[class_idx] += int((preds[mask] == class_idx).sum().item())
            all_preds.extend(preds.detach().cpu().tolist())
            all_labels.extend(y_batch.detach().cpu().tolist())

    per_class = []
    for class_idx in range(num_classes):
        total = int(class_total[class_idx].item())
        correct = int(class_correct[class_idx].item())
        per_class.append(
            {
                "class_index": class_idx,
                "total": total,
                "correct": correct,
                "accuracy": correct / total if total else float("nan"),
            }
        )

    return {
        "loss": total_loss / max(total_count, 1),
        "accuracy": total_correct / max(total_count, 1),
        "correct": total_correct,
        "total": total_count,
        "per_class": per_class,
        "labels": all_labels,
        "predictions": all_preds,
    }


def train_model(
    model: SmallCIFARNet,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    cfg: RunConfig,
    epochs: int,
    device: torch.device,
    phase_name: str,
) -> tuple[SmallCIFARNet, list[TrainHistoryRow]]:
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    criterion = nn.CrossEntropyLoss()
    train_loader = make_loader(train_x, train_y, cfg.batch_size, shuffle=True, device=device)
    val_loader = make_loader(val_x, val_y, cfg.batch_size, shuffle=False, device=device)
    history: list[TrainHistoryRow] = []
    best_state: dict[str, torch.Tensor] | None = None
    best_val_acc = -math.inf

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0
        progress = tqdm(train_loader, desc=f"{phase_name} epoch {epoch}/{epochs}", leave=False)
        for x_batch, y_batch in progress:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

            preds = logits.argmax(dim=1)
            running_loss += float(loss.item()) * int(y_batch.numel())
            running_correct += int((preds == y_batch).sum().item())
            running_total += int(y_batch.numel())
            progress.set_postfix(acc=running_correct / max(running_total, 1))

        val_metrics = evaluate_loader(model, val_loader, device, len(cfg.classes))
        train_loss = running_loss / max(running_total, 1)
        train_acc = running_correct / max(running_total, 1)
        val_acc = float(val_metrics["accuracy"])
        history.append(
            TrainHistoryRow(
                epoch=epoch,
                train_loss=train_loss,
                train_acc=train_acc,
                val_loss=float(val_metrics["loss"]),
                val_acc=val_acc,
            )
        )
        print(
            f"{phase_name} epoch {epoch:02d}: "
            f"train_acc={train_acc:.3f}, val_acc={val_acc:.3f}, val_loss={float(val_metrics['loss']):.4f}"
        )
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy({key: value.detach().cpu() for key, value in model.state_dict().items()})

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)
    return model, history


def predict_targets(
    model: nn.Module,
    target_x: torch.Tensor,
    target_y: torch.Tensor,
    device: torch.device,
    class_names: list[str],
) -> dict[str, Any]:
    loader = make_loader(target_x, target_y, batch_size=len(target_y), shuffle=False, device=device)
    metrics = evaluate_loader(model, loader, device, len(class_names))
    predictions = [class_names[idx] for idx in metrics["predictions"]]
    labels = [class_names[idx] for idx in metrics["labels"]]
    return {
        "accuracy": metrics["accuracy"],
        "labels": labels,
        "predictions": predictions,
        "prediction_indices": metrics["predictions"],
    }


def select_clean_correct_targets(
    model: nn.Module,
    target_x: torch.Tensor,
    target_y: torch.Tensor,
    cfg: RunConfig,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    loader = make_loader(target_x, target_y, cfg.batch_size, shuffle=False, device=device)
    model.eval()
    correct_indices: list[int] = []
    offset = 0
    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            preds = model(x_batch).argmax(dim=1)
            matches = (preds == y_batch).detach().cpu().tolist()
            for local_idx, is_correct in enumerate(matches):
                if is_correct:
                    correct_indices.append(offset + local_idx)
                    if len(correct_indices) == cfg.num_targets:
                        selected = torch.tensor(correct_indices, dtype=torch.long)
                        return target_x[selected].clone(), target_y[selected].clone()
            offset += int(y_batch.numel())

    raise RuntimeError(
        f"Only {len(correct_indices)} of {cfg.num_targets} requested targets were correctly classified by the clean model. "
        "Increase --target-pool-size, --clean-epochs, or choose an easier target class."
    )


def project_to_l2_ball(x: torch.Tensor, center: torch.Tensor, epsilon: float) -> torch.Tensor:
    delta = x - center
    flat = delta.flatten(start_dim=1)
    norms = torch.linalg.vector_norm(flat, ord=2, dim=1).clamp_min(1e-12)
    scale = torch.clamp(epsilon / norms, max=1.0).view(-1, 1, 1, 1)
    return center + delta * scale


def generate_single_poison(
    model: SmallCIFARNet,
    base_image: torch.Tensor,
    target_image: torch.Tensor,
    cfg: RunConfig,
    device: torch.device,
) -> tuple[torch.Tensor, list[torch.Tensor], list[float], list[int]]:
    model.eval()
    base = base_image.unsqueeze(0).to(device)
    x = base.clone().detach()
    target = target_image.unsqueeze(0).to(device)
    with torch.no_grad():
        target_features = model.extract_features(target).detach()

    snapshots = [x.detach().cpu().squeeze(0)]
    snapshot_steps = [0]
    losses: list[float] = []

    for step in range(1, cfg.poison_iters + 1):
        x.requires_grad_(True)
        features = model.extract_features(x)
        feature_loss = torch.mean((features - target_features) ** 2)
        feature_loss.backward()
        losses.append(float(feature_loss.detach().cpu().item()))

        with torch.no_grad():
            if x.grad is None:
                raise RuntimeError("Poison image gradient was unexpectedly None.")
            x = x - cfg.poison_lr * x.grad
            x = project_to_l2_ball(x, base, cfg.poison_epsilon)
            x = x.clamp(0.0, 1.0).detach()

        if step % cfg.snapshot_every == 0 or step == cfg.poison_iters:
            snapshots.append(x.detach().cpu().squeeze(0))
            snapshot_steps.append(step)

    return x.detach().cpu().squeeze(0), snapshots, losses, snapshot_steps


def generate_poisons(
    model: SmallCIFARNet,
    splits: SplitBundle,
    cfg: RunConfig,
    device: torch.device,
) -> tuple[torch.Tensor, list[list[torch.Tensor]], list[list[float]], list[int]]:
    poison_images: list[torch.Tensor] = []
    all_snapshots: list[list[torch.Tensor]] = []
    all_losses: list[list[float]] = []
    shared_steps: list[int] = []
    count = min(cfg.num_poisons, splits.base_x.shape[0], splits.target_x.shape[0])

    for poison_idx in tqdm(range(count), desc="Generating poisons"):
        poison, snapshots, losses, snapshot_steps = generate_single_poison(
            model=model,
            base_image=splits.base_x[poison_idx],
            target_image=splits.target_x[poison_idx],
            cfg=cfg,
            device=device,
        )
        poison_images.append(poison)
        all_snapshots.append(snapshots)
        all_losses.append(losses)
        shared_steps = snapshot_steps

    return torch.stack(poison_images), all_snapshots, all_losses, shared_steps


def image_to_numpy(image: torch.Tensor) -> np.ndarray:
    image = image.detach().cpu().clamp(0.0, 1.0)
    return image.permute(1, 2, 0).numpy()


def save_image_grid(
    images: torch.Tensor,
    path: Path,
    titles: list[str] | None = None,
    ncols: int = 5,
    figsize_per_image: float = 2.0,
) -> None:
    count = images.shape[0]
    ncols = min(ncols, count)
    nrows = int(math.ceil(count / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(figsize_per_image * ncols, figsize_per_image * nrows),
        squeeze=False,
    )
    for ax in axes.flat:
        ax.axis("off")
    for idx, image in enumerate(images):
        ax = axes[idx // ncols][idx % ncols]
        ax.imshow(image_to_numpy(image))
        ax.axis("off")
        if titles:
            ax.set_title(titles[idx], fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_poison_evolution(
    all_snapshots: list[list[torch.Tensor]],
    snapshot_steps: list[int],
    path: Path,
    max_rows: int = 10,
) -> None:
    rows = min(max_rows, len(all_snapshots))
    cols = len(snapshot_steps)
    fig, axes = plt.subplots(rows, cols, figsize=(1.8 * cols, 1.8 * rows), squeeze=False)
    for row in range(rows):
        for col in range(cols):
            ax = axes[row][col]
            ax.imshow(image_to_numpy(all_snapshots[row][col]))
            ax.axis("off")
            if row == 0:
                ax.set_title(f"iter {snapshot_steps[col]}", fontsize=8)
            if col == 0:
                ax.set_ylabel(f"poison {row}", fontsize=8)
    fig.suptitle("Poison images during feature-collision optimization", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def save_poison_triplets(
    targets: torch.Tensor,
    bases: torch.Tensor,
    poisons: torch.Tensor,
    path: Path,
) -> None:
    count = poisons.shape[0]
    fig, axes = plt.subplots(count, 3, figsize=(6, 1.8 * count), squeeze=False)
    col_titles = ["target T", "base B", "final poison"]
    for row in range(count):
        for col, images in enumerate([targets, bases, poisons]):
            ax = axes[row][col]
            ax.imshow(image_to_numpy(images[row]))
            ax.axis("off")
            if row == 0:
                ax.set_title(col_titles[col], fontsize=9)
            if col == 0:
                ax.set_ylabel(f"pair {row}", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def save_loss_plot(all_losses: list[list[float]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    for idx, losses in enumerate(all_losses):
        ax.plot(losses, linewidth=1.0, alpha=0.8, label=f"poison {idx}")
    ax.set_xlabel("Poison iteration")
    ax.set_ylabel("Feature MSE")
    ax.set_title("Feature distance during poison optimization")
    if len(all_losses) <= 10:
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_accuracy_plot(
    clean_test: dict[str, Any],
    poisoned_test: dict[str, Any],
    class_names: list[str],
    path: Path,
) -> None:
    labels = ["overall", *class_names]
    clean_values = [clean_test["accuracy"], *[row["accuracy"] for row in clean_test["per_class"]]]
    poisoned_values = [poisoned_test["accuracy"], *[row["accuracy"] for row in poisoned_test["per_class"]]]
    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - width / 2, clean_values, width, label="clean model")
    ax.bar(x + width / 2, poisoned_values, width, label="poisoned model")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.05)
    ax.set_title("Accuracy before and after poisoning")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_training_curves(
    clean_history: list[TrainHistoryRow],
    poisoned_history: list[TrainHistoryRow],
    path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for history, label in [(clean_history, "clean"), (poisoned_history, "poisoned")]:
        epochs = [row.epoch for row in history]
        axes[0].plot(epochs, [row.train_acc for row in history], marker="o", label=f"{label} train")
        axes[0].plot(epochs, [row.val_acc for row in history], marker="s", label=f"{label} val")
        axes[1].plot(epochs, [row.train_loss for row in history], marker="o", label=f"{label} train")
        axes[1].plot(epochs, [row.val_loss for row in history], marker="s", label=f"{label} val")
    axes[0].set_title("Training and validation accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend(fontsize=8)
    axes[1].set_title("Training and validation loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def serializable_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in metrics.items()
        if key not in {"labels", "predictions"}
    }


def add_class_names_to_metrics(metrics: dict[str, Any], class_names: list[str]) -> dict[str, Any]:
    metrics = copy.deepcopy(metrics)
    for row in metrics["per_class"]:
        row["class_name"] = class_names[row["class_index"]]
    return metrics


def confusion_as_list(labels: list[int], predictions: list[int], num_classes: int) -> list[list[int]]:
    return confusion_matrix(labels, predictions, labels=list(range(num_classes))).tolist()


def save_json(path: Path, data: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)


def make_markdown_table(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    header = "| " + " | ".join(rows[0]) + " |"
    separator = "| " + " | ".join(["---"] * len(rows[0])) + " |"
    body = ["| " + " | ".join(row) + " |" for row in rows[1:]]
    return "\n".join([header, separator, *body])


def pct(value: float) -> str:
    return f"{100.0 * value:.1f}%"


def markdown_data_source(cfg: RunConfig) -> str:
    if cfg.data_source == "torchvision":
        return "`torchvision.datasets.CIFAR10(download=True)`"
    if cfg.data_source == "kaggle":
        return f'`kagglehub.dataset_download("{cfg.kaggle_dataset}")`'
    return f"a local CIFAR-10 directory at `{cfg.dataset_path}`"


def latex_data_source(cfg: RunConfig) -> str:
    if cfg.data_source == "torchvision":
        return r"\path{torchvision.datasets.CIFAR10(download=True)}"
    if cfg.data_source == "kaggle":
        return rf'\path{{kagglehub.dataset_download("{latex_escape(cfg.kaggle_dataset)}")}}'
    return rf"\path{{{latex_escape(cfg.dataset_path)}}}"


def latex_escape(value: Any) -> str:
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in text)


def latex_pct(value: float) -> str:
    return latex_escape(pct(value))


def make_latex_table(headers: list[str], rows: list[list[str]], column_spec: str | None = None) -> str:
    if column_spec is None:
        column_spec = "l" * len(headers)
    lines = [
        r"\begin{tabular}{" + column_spec + "}",
        r"\toprule",
        " & ".join(latex_escape(header) for header in headers) + r" \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(" & ".join(latex_escape(cell) for cell in row) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines)


def _flipped_target_indices(
    poisoned_targets: dict[str, Any],
    base_class: str,
    num_poisons: int,
) -> list[int]:
    return [
        idx
        for idx, pred in enumerate(poisoned_targets["predictions"][:num_poisons])
        if pred == base_class
    ]


def _format_loss_summary(final_feature_losses: list[float] | None, flipped: list[int]) -> str:
    if not final_feature_losses:
        return ""
    losses = [float(loss) for loss in final_feature_losses if loss is not None]
    if not losses:
        return ""
    min_idx = min(range(len(losses)), key=lambda i: losses[i])
    max_idx = max(range(len(losses)), key=lambda i: losses[i])
    flipped_str = (
        ", ".join(f"target {idx} (loss {losses[idx]:.3f})" for idx in flipped) if flipped else "none"
    )
    return (
        f"Final feature distances ranged from {losses[min_idx]:.3f} (target {min_idx}) to "
        f"{losses[max_idx]:.3f} (target {max_idx}); flipped targets: {flipped_str}."
    )


def write_latex_report(
    run_dir: Path,
    cfg: RunConfig,
    clean_test: dict[str, Any],
    poisoned_test: dict[str, Any],
    clean_targets: dict[str, Any],
    poisoned_targets: dict[str, Any],
    attack_success_count: int,
    clean_history: list[TrainHistoryRow],
    poisoned_history: list[TrainHistoryRow],
    final_feature_losses: list[float] | None = None,
) -> None:
    metric_rows = [
        [
            "Validation best epoch",
            str(max(clean_history, key=lambda row: row.val_acc).epoch),
            str(max(poisoned_history, key=lambda row: row.val_acc).epoch),
        ],
        ["Test accuracy", pct(clean_test["accuracy"]), pct(poisoned_test["accuracy"])],
        ["Target accuracy", pct(clean_targets["accuracy"]), pct(poisoned_targets["accuracy"])],
        [
            f"Targets predicted as {cfg.base_class}",
            str(sum(1 for pred in clean_targets["predictions"] if pred == cfg.base_class)),
            f"{attack_success_count}/{cfg.num_poisons}",
        ],
    ]

    class_rows = [
        [
            clean_row["class_name"],
            pct(clean_row["accuracy"]),
            pct(poisoned_row["accuracy"]),
        ]
        for clean_row, poisoned_row in zip(clean_test["per_class"], poisoned_test["per_class"])
    ]

    target_rows = [
        [str(idx), label, clean_pred, poisoned_pred]
        for idx, (label, clean_pred, poisoned_pred) in enumerate(
            zip(clean_targets["labels"], clean_targets["predictions"], poisoned_targets["predictions"])
        )
    ]

    flipped = _flipped_target_indices(poisoned_targets, cfg.base_class, cfg.num_poisons)
    if attack_success_count == 0:
        success_sentence = (
            f"None of the {cfg.num_poisons} targets flipped to the base class "
            f"({cfg.base_class}) after retraining."
        )
    else:
        flipped_list = ", ".join(str(idx) for idx in flipped)
        success_sentence = (
            f"The attack flipped {attack_success_count} of {cfg.num_poisons} targets "
            f"(target index {flipped_list}) to the base class ({cfg.base_class})."
        )

    loss_summary = _format_loss_summary(final_feature_losses, flipped)
    if attack_success_count == 0:
        outcome_sentence = (
            "No target flipped, so the per-target feature distances were not low enough or stable enough "
            "across retraining for the base-class cluster to absorb any target."
        )
    elif attack_success_count == cfg.num_poisons:
        outcome_sentence = (
            "Every target flipped, indicating the poisons formed a strong feature-collision cluster around the "
            "base-class region for all targets."
        )
    else:
        outcome_sentence = (
            f"Only {attack_success_count} of {cfg.num_poisons} targets flipped. Final feature loss alone did not "
            f"predict success: targets with the lowest residual loss did not all flip, and the flipped target was "
            f"not necessarily the one with the smallest loss. The decision boundary that the retrained model "
            f"learns also depends on which other "
            f"{cfg.base_class} examples it sees during training and on small SGD-induced variations between the "
            f"clean and poisoned runs."
        )
    causes_sentence = (
        f"Likely reasons more targets did not flip: the L2/Frobenius radius "
        f"({cfg.poison_epsilon}) bounds how much each poison can deform toward its target, "
        f"the small CNN feature extractor changes between clean and poisoned training so feature collision in "
        f"the clean model does not perfectly transfer, and {cfg.num_poisons} poisons is a small budget against "
        f"{cfg.images_per_class} clean {cfg.base_class} training images."
    )

    report = rf"""
\documentclass[10pt]{{article}}
\usepackage[margin=0.6in]{{geometry}}
\usepackage{{graphicx}}
\usepackage{{booktabs}}
\usepackage{{float}}
\usepackage{{caption}}
\usepackage{{hyperref}}
\usepackage{{amsmath}}
\captionsetup{{font=small,skip=2pt}}
\setlength{{\textfloatsep}}{{4pt}}
\setlength{{\intextsep}}{{4pt}}
\setlength{{\abovecaptionskip}}{{2pt}}
\setlength{{\belowcaptionskip}}{{2pt}}
\setlength{{\parskip}}{{2pt}}
\pagestyle{{empty}}

\begin{{document}}

\begin{{center}}
{{\large\bfseries CS 228 Assignment 2: Clean-Label Poisoning on CIFAR-10}}
\end{{center}}

\noindent\textbf{{Setup.}} Four-class CIFAR-10 subset (\texttt{{{latex_escape(", ".join(cfg.classes))}}}) loaded with
{latex_data_source(cfg)}: {cfg.images_per_class} train and {cfg.val_per_class} validation images per class, target class
\texttt{{{latex_escape(cfg.target_class)}}}, base class \texttt{{{latex_escape(cfg.base_class)}}}. {cfg.num_targets} held-out
targets were chosen from a {cfg.target_pool_size}-image pool so the clean model classifies all of them correctly, and
{cfg.num_poisons} base images were selected for one poison per target--base pair. All poison labels remain the base-class
label. The model is a small CNN with three convolution blocks and a 256-d feature layer before the logits. Poisons are
produced by feature collision: minimizing $\|f(x)-f(t)\|_2^2$, projecting $x$ to an L2/Frobenius ball of radius
{cfg.poison_epsilon} around the base image, and clipping to $[0,1]$ each step.

\begin{{table}}[H]
\centering\small
\begin{{minipage}}[t]{{0.48\linewidth}}
\centering
\captionof{{table}}{{Clean vs.\ poisoned model metrics.}}
{make_latex_table(["Metric", "Clean", "Poisoned"], metric_rows, "lcc")}
\end{{minipage}}\hfill
\begin{{minipage}}[t]{{0.48\linewidth}}
\centering
\captionof{{table}}{{Per-class test accuracy.}}
{make_latex_table(["Class", "Clean", "Poisoned"], class_rows, "lcc")}
\end{{minipage}}
\end{{table}}

\noindent {latex_escape(success_sentence)}

\begin{{table}}[H]
\centering\small
\captionof{{table}}{{Held-out target predictions before and after poisoning.}}
{make_latex_table(["Target", "True class", "Before poisoning", "After poisoning"], target_rows, "clcc")}
\end{{table}}

\begin{{figure}}[H]
\centering
\includegraphics[width=\textwidth,height=0.30\textheight,keepaspectratio]{{poison_evolution.png}}
\caption{{Poison images during feature-collision optimization (snapshots every {cfg.snapshot_every} iterations; rows = poisons, columns = iteration).}}
\end{{figure}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.95\textwidth,height=0.14\textheight,keepaspectratio]{{final_poisons.png}}
\caption{{Final clean-label poison images (all labeled \texttt{{{latex_escape(cfg.base_class)}}}).}}
\end{{figure}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.55\textwidth,height=0.45\textheight,keepaspectratio]{{target_base_poison_triplets.png}}
\caption{{Target, base, and final poison for each pair (one row per target).}}
\end{{figure}}

\noindent\textbf{{Discussion.}} {latex_escape(outcome_sentence)}{(' ' + latex_escape(loss_summary)) if loss_summary else ''} {latex_escape(causes_sentence)}

\end{{document}}
"""
    (run_dir / "report.tex").write_text(textwrap.dedent(report).strip() + "\n", encoding="utf-8")


def write_report(
    run_dir: Path,
    cfg: RunConfig,
    clean_test: dict[str, Any],
    poisoned_test: dict[str, Any],
    clean_targets: dict[str, Any],
    poisoned_targets: dict[str, Any],
    attack_success_count: int,
    clean_history: list[TrainHistoryRow],
    poisoned_history: list[TrainHistoryRow],
    final_feature_losses: list[float] | None = None,
) -> None:
    metric_rows = [["Metric", "Clean model", "Poisoned model"]]
    metric_rows.append(["Validation best epoch", str(max(clean_history, key=lambda r: r.val_acc).epoch), str(max(poisoned_history, key=lambda r: r.val_acc).epoch)])
    metric_rows.append(["Test accuracy", pct(clean_test["accuracy"]), pct(poisoned_test["accuracy"])])
    metric_rows.append(["Target accuracy", pct(clean_targets["accuracy"]), pct(poisoned_targets["accuracy"])])
    metric_rows.append(
        [
            f"Targets predicted as {cfg.base_class}",
            str(sum(1 for pred in clean_targets["predictions"] if pred == cfg.base_class)),
            f"{attack_success_count}/{cfg.num_poisons}",
        ]
    )

    class_rows = [["Class", "Clean test acc.", "Poisoned test acc."]]
    for clean_row, poisoned_row in zip(clean_test["per_class"], poisoned_test["per_class"]):
        class_rows.append(
            [
                clean_row["class_name"],
                pct(clean_row["accuracy"]),
                pct(poisoned_row["accuracy"]),
            ]
        )

    target_rows = [["Target #", "True class", "Before poisoning", "After poisoning"]]
    for idx, (label, clean_pred, poisoned_pred) in enumerate(
        zip(clean_targets["labels"], clean_targets["predictions"], poisoned_targets["predictions"])
    ):
        target_rows.append([str(idx), label, clean_pred, poisoned_pred])

    flipped = _flipped_target_indices(poisoned_targets, cfg.base_class, cfg.num_poisons)
    if attack_success_count == 0:
        success_sentence = (
            f"None of the {cfg.num_poisons} targets flipped to the base class "
            f"(`{cfg.base_class}`) after retraining."
        )
    else:
        flipped_list = ", ".join(str(idx) for idx in flipped)
        success_sentence = (
            f"The attack flipped {attack_success_count} of {cfg.num_poisons} targets "
            f"(target index {flipped_list}) to the base class (`{cfg.base_class}`)."
        )

    loss_summary = _format_loss_summary(final_feature_losses, flipped)
    if attack_success_count == 0:
        outcome_sentence = (
            "No target flipped, so the per-target feature distances were not low enough or stable enough "
            "across retraining for the base-class cluster to absorb any target."
        )
    elif attack_success_count == cfg.num_poisons:
        outcome_sentence = (
            "Every target flipped, indicating the poisons formed a strong feature-collision cluster around the "
            "base-class region for all targets."
        )
    else:
        outcome_sentence = (
            f"Only {attack_success_count} of {cfg.num_poisons} targets flipped. Final feature loss alone did not "
            f"predict success: targets with the lowest residual loss did not all flip, and the flipped target was "
            f"not necessarily the one with the smallest loss."
        )
    causes_sentence = (
        f"Likely reasons more targets did not flip: the L2/Frobenius radius "
        f"({cfg.poison_epsilon}) bounds how much each poison can deform toward its target, the small CNN feature "
        f"extractor changes between clean and poisoned training so feature collision in the clean model does not "
        f"perfectly transfer, and {cfg.num_poisons} poisons is a small budget against {cfg.images_per_class} clean "
        f"`{cfg.base_class}` training images."
    )

    discussion = " ".join(filter(None, [outcome_sentence, loss_summary, causes_sentence]))

    report = f"""# CS 228 Assignment 2: Clean-Label Poisoning on CIFAR-10

## Setup

Four-class CIFAR-10 subset (`{", ".join(cfg.classes)}`) loaded with {markdown_data_source(cfg)}:
{cfg.images_per_class} train and {cfg.val_per_class} validation images per class, target class `{cfg.target_class}`,
base class `{cfg.base_class}`. {cfg.num_targets} held-out targets were chosen from a {cfg.target_pool_size}-image pool so
that the clean model classifies all of them correctly, and {cfg.num_poisons} base images were selected for one poison per
target-base pair. All poison labels remain the base-class label. The model is a small CNN with three convolution blocks and
a 256-d feature layer before the logits. Poisons are produced by feature collision: minimizing `||f(x) - f(t)||^2`,
projecting `x` to an L2/Frobenius ball of radius {cfg.poison_epsilon} around the base image, and clipping to [0,1] each step.

## Results

{make_markdown_table(metric_rows)}

{success_sentence}

{make_markdown_table(class_rows)}

{make_markdown_table(target_rows)}

![Poison evolution](poison_evolution.png)

![Final poisons](final_poisons.png)

![Target/base/poison triplets](target_base_poison_triplets.png)

## Discussion

{discussion}
"""
    (run_dir / "report.md").write_text(textwrap.dedent(report).strip() + "\n", encoding="utf-8")


def run_experiment(cfg: RunConfig) -> Path:
    set_seed(cfg.seed)
    device = choose_device(cfg.device)
    print(f"Using device: {device}")
    dataset_root = get_dataset_root(cfg)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(cfg.output_dir) / f"run_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    train_x, train_y, test_x, test_y = load_cifar10_subset(dataset_root, cfg.classes, cfg)
    splits = build_splits(train_x, train_y, test_x, test_y, cfg)
    print(
        "Split sizes: "
        f"train={len(splits.train_y)}, val={len(splits.val_y)}, test={len(splits.test_y)}, "
        f"targets={len(splits.target_y)}, bases={len(splits.base_x)}"
    )

    save_image_grid(
        splits.target_x,
        run_dir / "held_out_targets.png",
        titles=[f"target {idx}" for idx in range(len(splits.target_y))],
    )
    save_image_grid(
        splits.base_x,
        run_dir / "base_images.png",
        titles=[f"base {idx}" for idx in range(len(splits.base_x))],
    )

    clean_model = SmallCIFARNet(num_classes=len(cfg.classes))
    clean_model, clean_history = train_model(
        clean_model,
        splits.train_x,
        splits.train_y,
        splits.val_x,
        splits.val_y,
        cfg,
        cfg.clean_epochs,
        device,
        phase_name="clean",
    )
    splits.target_x, splits.target_y = select_clean_correct_targets(
        clean_model,
        splits.target_x,
        splits.target_y,
        cfg,
        device,
    )
    save_image_grid(
        splits.target_x,
        run_dir / "held_out_targets.png",
        titles=[f"target {idx}" for idx in range(len(splits.target_y))],
    )
    val_loader = make_loader(splits.val_x, splits.val_y, cfg.batch_size, shuffle=False, device=device)
    test_loader = make_loader(splits.test_x, splits.test_y, cfg.batch_size, shuffle=False, device=device)
    clean_val = add_class_names_to_metrics(evaluate_loader(clean_model, val_loader, device, len(cfg.classes)), cfg.classes)
    clean_test = add_class_names_to_metrics(evaluate_loader(clean_model, test_loader, device, len(cfg.classes)), cfg.classes)
    clean_targets = predict_targets(clean_model, splits.target_x, splits.target_y, device, cfg.classes)
    print(f"Clean model target predictions: {clean_targets['predictions']}")

    poisons, all_snapshots, all_losses, snapshot_steps = generate_poisons(clean_model, splits, cfg, device)
    poison_labels = torch.full((poisons.shape[0],), splits.base_label, dtype=torch.long)
    poisoned_train_x = torch.cat([splits.train_x, poisons], dim=0)
    poisoned_train_y = torch.cat([splits.train_y, poison_labels], dim=0)

    save_poison_evolution(all_snapshots, snapshot_steps, run_dir / "poison_evolution.png")
    save_image_grid(
        poisons,
        run_dir / "final_poisons.png",
        titles=[f"poison {idx}" for idx in range(poisons.shape[0])],
    )
    save_poison_triplets(
        splits.target_x[: poisons.shape[0]],
        splits.base_x[: poisons.shape[0]],
        poisons,
        run_dir / "target_base_poison_triplets.png",
    )
    save_loss_plot(all_losses, run_dir / "poison_feature_losses.png")

    poisoned_model = SmallCIFARNet(num_classes=len(cfg.classes))
    poisoned_model, poisoned_history = train_model(
        poisoned_model,
        poisoned_train_x,
        poisoned_train_y,
        splits.val_x,
        splits.val_y,
        cfg,
        cfg.poisoned_epochs,
        device,
        phase_name="poisoned",
    )
    poisoned_val = add_class_names_to_metrics(
        evaluate_loader(poisoned_model, val_loader, device, len(cfg.classes)), cfg.classes
    )
    poisoned_test = add_class_names_to_metrics(
        evaluate_loader(poisoned_model, test_loader, device, len(cfg.classes)), cfg.classes
    )
    poisoned_targets = predict_targets(poisoned_model, splits.target_x, splits.target_y, device, cfg.classes)
    attack_success_count = sum(1 for pred in poisoned_targets["predictions"][: cfg.num_poisons] if pred == cfg.base_class)
    print(f"Poisoned model target predictions: {poisoned_targets['predictions']}")
    print(f"Attack success count: {attack_success_count}/{cfg.num_poisons}")

    save_accuracy_plot(clean_test, poisoned_test, cfg.classes, run_dir / "accuracy_comparison.png")
    save_training_curves(clean_history, poisoned_history, run_dir / "training_curves.png")

    metrics = {
        "config": asdict(cfg),
        "device": str(device),
        "dataset_root": str(dataset_root),
        "split_sizes": {
            "clean_train": int(len(splits.train_y)),
            "poisoned_train": int(len(poisoned_train_y)),
            "validation": int(len(splits.val_y)),
            "test": int(len(splits.test_y)),
            "targets": int(len(splits.target_y)),
            "poisons": int(poisons.shape[0]),
        },
        "clean_history": [asdict(row) for row in clean_history],
        "poisoned_history": [asdict(row) for row in poisoned_history],
        "clean_validation": serializable_metrics(clean_val),
        "poisoned_validation": serializable_metrics(poisoned_val),
        "clean_test": serializable_metrics(clean_test),
        "poisoned_test": serializable_metrics(poisoned_test),
        "clean_targets": clean_targets,
        "poisoned_targets": poisoned_targets,
        "attack_success_count": attack_success_count,
        "classification_report_clean": classification_report(
            clean_test["labels"], clean_test["predictions"], target_names=cfg.classes, output_dict=True
        ),
        "classification_report_poisoned": classification_report(
            poisoned_test["labels"], poisoned_test["predictions"], target_names=cfg.classes, output_dict=True
        ),
        "confusion_matrix_clean": confusion_as_list(clean_test["labels"], clean_test["predictions"], len(cfg.classes)),
        "confusion_matrix_poisoned": confusion_as_list(
            poisoned_test["labels"], poisoned_test["predictions"], len(cfg.classes)
        ),
        "final_feature_losses": [losses[-1] if losses else None for losses in all_losses],
    }
    save_json(run_dir / "metrics.json", metrics)
    final_feature_losses = metrics["final_feature_losses"]
    write_report(
        run_dir=run_dir,
        cfg=cfg,
        clean_test=clean_test,
        poisoned_test=poisoned_test,
        clean_targets=clean_targets,
        poisoned_targets=poisoned_targets,
        attack_success_count=attack_success_count,
        clean_history=clean_history,
        poisoned_history=poisoned_history,
        final_feature_losses=final_feature_losses,
    )
    write_latex_report(
        run_dir=run_dir,
        cfg=cfg,
        clean_test=clean_test,
        poisoned_test=poisoned_test,
        clean_targets=clean_targets,
        poisoned_targets=poisoned_targets,
        attack_success_count=attack_success_count,
        clean_history=clean_history,
        poisoned_history=poisoned_history,
        final_feature_losses=final_feature_losses,
    )
    print(f"Saved run outputs to: {run_dir}")
    return run_dir


def main() -> None:
    cfg = parse_args()
    run_experiment(cfg)


if __name__ == "__main__":
    main()
