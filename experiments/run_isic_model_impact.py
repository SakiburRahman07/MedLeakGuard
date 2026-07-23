# SPDX-License-Identifier: Apache-2.0
"""ResNet-18 comparison of naïve image-level and MedLeakGuard lesion-safe splits."""

from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from medleakguard import AuditConfig, Auditor
from medleakguard.io import ingest_manifest
from medleakguard.privacy import PrivacyGuard


def _imports() -> tuple[Any, Any, Any]:
    try:
        import torch
        import torchvision
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "The model-impact experiment requires 'medleakguard[benchmark]'"
        ) from exc
    return torch, torchvision, Image


def _seed_everything(torch: Any, seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def _naive_split(frame: pd.DataFrame, seed: int) -> dict[str, str]:
    indices = np.arange(len(frame))
    train, rest = train_test_split(
        indices, train_size=0.70, stratify=frame["label"], random_state=seed
    )
    val, test = train_test_split(
        rest,
        train_size=0.50,
        stratify=frame.iloc[rest]["label"],
        random_state=seed,
    )
    result = {}
    for name, values in (("train", train), ("val", val), ("test", test)):
        result.update({str(frame.iloc[index]["sample_id"]): name for index in values})
    return result


def _safe_split(config: AuditConfig, frame: pd.DataFrame, output: Path) -> dict[str, str]:
    audit_config = config.model_copy(deep=True)
    audit_config.runtime.output_dir = output
    audit_config.splitting.mode = "generate"
    result = Auditor(audit_config).run()
    exported = pd.read_csv(result.outputs["safe_splits"])
    privacy = PrivacyGuard(audit_config.privacy, output)
    token_to_raw = {
        privacy.token(sample_id, "sample"): sample_id
        for sample_id in frame["sample_id"].astype(str)
    }
    return {
        token_to_raw[str(row["sample_id"])]: str(row["safe_split"])
        for _, row in exported.iterrows()
        if str(row["sample_id"]) in token_to_raw
    }


def _ece(labels: np.ndarray, probabilities: np.ndarray, bins: int = 15) -> float:
    confidence = probabilities.max(axis=1)
    predicted = probabilities.argmax(axis=1)
    correct = predicted == labels
    result = 0.0
    for lower in np.linspace(0, 1, bins, endpoint=False):
        upper = lower + 1 / bins
        selected = (confidence >= lower) & (
            confidence < upper if upper < 1 else confidence <= upper
        )
        if selected.any():
            result += selected.mean() * abs(correct[selected].mean() - confidence[selected].mean())
    return float(result)


def _metrics(labels: np.ndarray, probabilities: np.ndarray, classes: int) -> dict[str, Any]:
    predictions = probabilities.argmax(axis=1)
    one_hot = np.eye(classes)[labels]
    try:
        auroc = float(roc_auc_score(one_hot, probabilities, multi_class="ovr", average="macro"))
    except ValueError:
        auroc = None
    return {
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_ovr_auroc": auroc,
        "ece": _ece(labels, probabilities),
        "per_class_recall": recall_score(
            labels, predictions, labels=np.arange(classes), average=None, zero_division=0
        )
        .astype(float)
        .tolist(),
    }


def _bootstrap(
    naive_labels: np.ndarray,
    naive: np.ndarray,
    safe_labels: np.ndarray,
    safe: np.ndarray,
    classes: int,
    iterations: int,
    seed: int,
) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    values: dict[str, list[float]] = {}
    if len(naive_labels) == 0 or len(safe_labels) == 0:
        return values
    for _ in range(iterations):
        naive_selected = rng.integers(0, len(naive_labels), len(naive_labels))
        safe_selected = rng.integers(0, len(safe_labels), len(safe_labels))
        naive_metrics = _metrics(naive_labels[naive_selected], naive[naive_selected], classes)
        safe_metrics = _metrics(safe_labels[safe_selected], safe[safe_selected], classes)
        for key in ("balanced_accuracy", "macro_f1", "accuracy", "ece"):
            values.setdefault(key, []).append(float(naive_metrics[key]) - float(safe_metrics[key]))
    return {
        key: [float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))]
        for key, samples in values.items()
    }


def _train_one(
    frame: pd.DataFrame,
    assignments: dict[str, str],
    *,
    seed: int,
    epochs: int,
    batch_size: int,
    image_size: int,
    learning_rate: float,
    weight_decay: float,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    torch, torchvision, Image = _imports()
    _seed_everything(torch, seed)
    classes = sorted(frame["label"].astype(str).unique())
    class_to_index = {label: index for index, label in enumerate(classes)}
    frame = frame.copy()
    frame["experiment_split"] = frame["sample_id"].astype(str).map(assignments)
    frame = frame[frame["experiment_split"].isin(["train", "val", "test"])]

    class Dataset(torch.utils.data.Dataset):
        def __init__(self, subset: pd.DataFrame, train: bool) -> None:
            self.subset = subset.reset_index(drop=True)
            transforms = [torchvision.transforms.Resize((image_size, image_size))]
            if train:
                transforms.extend(
                    [
                        torchvision.transforms.RandomHorizontalFlip(),
                        torchvision.transforms.RandomRotation(10),
                    ]
                )
            transforms.extend(
                [
                    torchvision.transforms.ToTensor(),
                    torchvision.transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ]
            )
            self.transform = torchvision.transforms.Compose(transforms)

        def __len__(self) -> int:
            return len(self.subset)

        def __getitem__(self, index: int) -> tuple[Any, int]:
            row = self.subset.iloc[index]
            with Image.open(row["path"]) as image:
                tensor = self.transform(image.convert("RGB"))
            return tensor, class_to_index[str(row["label"])]

    loaders = {}
    for split in ("train", "val", "test"):
        dataset = Dataset(frame[frame["experiment_split"].eq(split)], split == "train")
        generator = torch.Generator().manual_seed(seed)
        loaders[split] = torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=split == "train",
            generator=generator,
            num_workers=0,
        )
    if any(len(loader.dataset) == 0 for loader in loaders.values()):
        raise ValueError("each experiment split must contain at least one sample")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = torchvision.models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, len(classes))
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    criterion = torch.nn.CrossEntropyLoss()

    def predict(loader: Any) -> tuple[np.ndarray, np.ndarray]:
        model.eval()
        labels, probabilities = [], []
        with torch.inference_mode():
            for images, targets in loader:
                logits = model(images.to(device))
                probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
                labels.append(targets.numpy())
        return np.concatenate(labels), np.concatenate(probabilities)

    best_score = -1.0
    best_state = None
    for _ in range(epochs):
        model.train()
        for images, targets in loaders["train"]:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images.to(device)), targets.to(device))
            loss.backward()
            optimizer.step()
        val_labels, val_probabilities = predict(loaders["val"])
        score = f1_score(
            val_labels, val_probabilities.argmax(axis=1), average="macro", zero_division=0
        )
        if score > best_score:
            best_score = float(score)
            best_state = copy.deepcopy(model.state_dict())
    assert best_state is not None
    model.load_state_dict(best_state)
    test_labels, test_probabilities = predict(loaders["test"])
    return _metrics(test_labels, test_probabilities, len(classes)), test_labels, test_probabilities


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("experiments/isic_model_impact.yaml"))
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    base = args.config.parent
    audit_path = (base / settings["audit_config"]).resolve()
    output = (base / settings["output_dir"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    audit_config = AuditConfig.from_yaml(audit_path)
    ingest = ingest_manifest(audit_config)
    if ingest.errors:
        raise ValueError("ISIC manifest validation failed before the model-impact experiment")
    frame = ingest.manifest.dropna(subset=["label"]).reset_index(drop=True)
    profile = settings["profile"]
    epochs = int(settings["epochs"][profile])
    batch_size = int(settings["batch_size"][profile])
    results = []
    for seed in settings["seeds"]:
        assignments = {
            "naive": _naive_split(frame, int(seed)),
            "safe": _safe_split(audit_config, frame, output / f"safe_audit_seed_{seed}"),
        }
        run_outputs = {}
        for name in ("naive", "safe"):
            run_outputs[name] = _train_one(
                frame,
                assignments[name],
                seed=int(seed),
                epochs=epochs,
                batch_size=batch_size,
                image_size=int(settings["image_size"]),
                learning_rate=float(settings["learning_rate"]),
                weight_decay=float(settings["weight_decay"]),
            )
        naive_metrics, naive_labels, naive_probabilities = run_outputs["naive"]
        safe_metrics, safe_labels, safe_probabilities = run_outputs["safe"]
        deltas = {
            key: float(naive_metrics[key]) - float(safe_metrics[key])
            for key in ("balanced_accuracy", "macro_f1", "accuracy", "ece")
        }
        results.append(
            {
                "seed": seed,
                "naive": naive_metrics,
                "safe": safe_metrics,
                "delta": deltas,
                "bootstrap_95_ci": _bootstrap(
                    naive_labels,
                    naive_probabilities,
                    safe_labels,
                    safe_probabilities,
                    naive_probabilities.shape[1],
                    int(settings["bootstrap_iterations"]),
                    int(seed),
                ),
                "note": "Validation-only model selection; identical optimization and augmentation.",
            }
        )
    (output / "model_impact_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
