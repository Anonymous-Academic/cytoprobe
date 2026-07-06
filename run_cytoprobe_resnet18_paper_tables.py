from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as functional
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, models, transforms

DSCC_CLASSES = ["ASC", "NORMAL", "SIL"]
SIP_CLASSES = ["im_Dyskeratotic", "im_Koilocytotic", "im_Metaplastic", "im_Parabasal", "im_Superficial-Intermediate"]

DATASET_SETTINGS = {
    "dscc": {
        "root": "DSCC",
        "classes": DSCC_CLASSES,
        "concepts": ["nuclear_atypia_hyperchromasia", "cytoplasmic_maturation"],
        "matrix": [[1, -1, 1], [0, 1, 0]],
    },
    "sip": {
        "root": "SIP",
        "classes": SIP_CLASSES,
        "concepts": [
            "nuclear_atypia_hyperchromasia",
            "cytoplasmic_maturation",
            "perinuclear_halo_cytoplasmic_clearing",
            "abnormal_keratinized_dense_cytoplasm",
            "metaplastic_immature_cytoplasm",
        ],
        "matrix": [
            [1, 1, 0, -1, -1],
            [-1, 0, 0, -1, 1],
            [-1, 1, -1, -1, -1],
            [1, -1, -1, -1, -1],
            [0, 0, 1, 1, -1],
        ],
    },
}

MODEL_VARIANTS = [
    {"key": "direct_resnet18", "name": "ResNet-18", "type": "direct", "prior_weight": 0.0, "anchor_weight": 0.0, "zero_weight": 0.0, "sparse_weight": 0.0, "decorrelation_weight": 0.0, "balance_weight": 0.0},
    {"key": "cytoprobe", "name": "CytoProbe", "type": "concept", "prior_weight": 0.5, "anchor_weight": 0.003, "zero_weight": 0.1, "sparse_weight": 1e-5, "decorrelation_weight": 1e-2, "balance_weight": 1e-2},
    {"key": "without_prior", "name": "w/o Prior", "type": "concept", "prior_weight": 0.0, "anchor_weight": 0.0, "zero_weight": 0.0, "sparse_weight": 1e-5, "decorrelation_weight": 1e-2, "balance_weight": 1e-2},
    {"key": "without_anchor", "name": "w/o Anchor", "type": "concept", "prior_weight": 0.5, "anchor_weight": 0.0, "zero_weight": 0.1, "sparse_weight": 1e-5, "decorrelation_weight": 1e-2, "balance_weight": 1e-2},
    {"key": "without_zero_prior", "name": "w/o Zero Prior", "type": "concept", "prior_weight": 0.5, "anchor_weight": 0.003, "zero_weight": 0.0, "sparse_weight": 1e-5, "decorrelation_weight": 1e-2, "balance_weight": 1e-2},
    {"key": "without_structural_regularization", "name": "w/o Structural Reg.", "type": "concept", "prior_weight": 0.5, "anchor_weight": 0.003, "zero_weight": 0.1, "sparse_weight": 0.0, "decorrelation_weight": 0.0, "balance_weight": 0.0},
]


def create_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, value) -> None:
    create_directory(path.parent)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: List[Dict]) -> None:
    create_directory(path.parent)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                fields.append(key)
                seen.add(key)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def parse_folds(text: str) -> List[int]:
    return [int(item.strip()) for item in text.split(",") if item.strip()]


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def finite_mean_std(values: Sequence[float]) -> Tuple[float, float]:
    array = np.asarray([value for value in values if np.isfinite(value)], dtype=np.float64)
    if array.size == 0:
        return float("nan"), float("nan")
    return float(array.mean()), float(array.std(ddof=0))


def format_mean_std(values: Sequence[float], decimals: int = 1) -> str:
    mean, std = finite_mean_std(values)
    if not np.isfinite(mean):
        return "nan"
    return f"{mean:.{decimals}f}±{std:.{decimals}f}"


def build_transforms(image_size: int):
    training_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(image_size, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    evaluation_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    return training_transform, evaluation_transform


def fold_directories(data_root: Path, dataset_name: str, fold: int) -> Tuple[Path, Path]:
    base = data_root / DATASET_SETTINGS[dataset_name]["root"] / "splited" / "seed_0_5fold" / str(fold)
    return base / "train", base / "validation"


def check_dataset(data_root: Path, dataset_name: str, fold: int, image_size: int) -> None:
    training_transform, evaluation_transform = build_transforms(image_size)
    train_dir, validation_dir = fold_directories(data_root, dataset_name, fold)
    if not train_dir.exists() or not validation_dir.exists():
        raise FileNotFoundError(f"Missing dataset split: {train_dir} or {validation_dir}")
    train_set = datasets.ImageFolder(str(train_dir), transform=training_transform)
    validation_set = datasets.ImageFolder(str(validation_dir), transform=evaluation_transform)
    expected_classes = DATASET_SETTINGS[dataset_name]["classes"]
    if train_set.classes != expected_classes:
        raise ValueError(f"Unexpected training classes for {dataset_name}: {train_set.classes}")
    if validation_set.classes != expected_classes:
        raise ValueError(f"Unexpected validation classes for {dataset_name}: {validation_set.classes}")


class ImageFolderSubsetWithLabels(Dataset):
    def __init__(self, folder: Path, transform, indices: Sequence[int] | None = None, labels: Sequence[int] | None = None):
        base_dataset = datasets.ImageFolder(str(folder), transform=None)
        self.classes = base_dataset.classes
        if indices is None:
            self.samples = list(base_dataset.samples)
        else:
            self.samples = [base_dataset.samples[index] for index in indices]
        self.transform = transform
        if labels is None:
            self.labels = [sample[1] for sample in self.samples]
        else:
            self.labels = [int(label) for label in labels]
        self.original_labels = [sample[1] for sample in self.samples]
        self.paths = [sample[0] for sample in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image = Image.open(self.paths[index]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, self.labels[index], index


def limited_indices(folder: Path, max_per_class: int) -> List[int] | None:
    if max_per_class <= 0:
        return None
    dataset = datasets.ImageFolder(str(folder), transform=None)
    counts = {class_index: 0 for class_index in range(len(dataset.classes))}
    indices = []
    for index, (_, label) in enumerate(dataset.samples):
        if counts[label] < max_per_class:
            indices.append(index)
            counts[label] += 1
    return indices


def create_datasets(data_root: Path, dataset_name: str, fold: int, image_size: int, max_per_class: int = 0, noisy_labels: Sequence[int] | None = None):
    training_transform, evaluation_transform = build_transforms(image_size)
    train_dir, validation_dir = fold_directories(data_root, dataset_name, fold)
    indices = limited_indices(train_dir, max_per_class)
    train_dataset = ImageFolderSubsetWithLabels(train_dir, training_transform, indices=indices, labels=noisy_labels)
    train_evaluation_dataset = ImageFolderSubsetWithLabels(train_dir, evaluation_transform, indices=indices, labels=noisy_labels)
    validation_indices = limited_indices(validation_dir, max_per_class)
    validation_dataset = ImageFolderSubsetWithLabels(validation_dir, evaluation_transform, indices=validation_indices)
    expected_classes = DATASET_SETTINGS[dataset_name]["classes"]
    for dataset in [train_dataset, train_evaluation_dataset, validation_dataset]:
        if dataset.classes != expected_classes:
            raise ValueError(f"Unexpected classes for {dataset_name}: {dataset.classes}")
    return train_dataset, train_evaluation_dataset, validation_dataset


def make_loader(dataset: Dataset, batch_size: int, shuffle: bool, workers: int) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers, pin_memory=torch.cuda.is_available())


def make_resnet18_encoder():
    try:
        network = models.resnet18(weights=None)
    except TypeError:
        network = models.resnet18(pretrained=False)
    feature_dim = network.fc.in_features
    network.fc = nn.Identity()
    return network, feature_dim


class DirectClassifier(nn.Module):
    def __init__(self, class_count: int):
        super().__init__()
        self.encoder, feature_dim = make_resnet18_encoder()
        self.classifier = nn.Linear(feature_dim, class_count)

    def forward(self, images):
        features = self.encoder(images)
        logits = self.classifier(features)
        return {"logits": logits}


class ConceptBottleneckClassifier(nn.Module):
    def __init__(self, class_count: int, concept_count: int, temperature: float):
        super().__init__()
        self.encoder, feature_dim = make_resnet18_encoder()
        self.concept_layer = nn.Linear(feature_dim, concept_count)
        self.classifier = nn.Linear(concept_count, class_count)
        self.anchor_scale_raw = nn.Parameter(torch.tensor(0.0))
        self.temperature = float(temperature)

    def forward(self, images):
        features = self.encoder(images)
        concept_logits = self.concept_layer(features)
        concepts = torch.sigmoid(concept_logits / self.temperature)
        logits = self.classifier(concepts)
        return {"logits": logits, "concepts": concepts, "concept_logits": concept_logits}


def build_model(variant: Dict, class_count: int, concept_count: int, temperature: float) -> nn.Module:
    if variant["type"] == "direct":
        return DirectClassifier(class_count)
    return ConceptBottleneckClassifier(class_count, concept_count, temperature)


def prior_losses(concepts, labels, matrix, high_value: float, low_value: float, neutral_value: float):
    directions = matrix[:, labels].transpose(0, 1)
    positive_target = torch.full_like(concepts, high_value)
    negative_target = torch.full_like(concepts, low_value)
    neutral_target = torch.full_like(concepts, neutral_value)
    positive_mask = directions > 0
    negative_mask = directions < 0
    neutral_mask = directions == 0
    nonzero_mask = positive_mask | negative_mask
    prior_loss = torch.tensor(0.0, device=concepts.device)
    zero_loss = torch.tensor(0.0, device=concepts.device)
    if nonzero_mask.any():
        targets = torch.where(positive_mask, positive_target, negative_target)
        prior_loss = functional.mse_loss(concepts[nonzero_mask], targets[nonzero_mask])
    if neutral_mask.any():
        zero_loss = functional.mse_loss(concepts[neutral_mask], neutral_target[neutral_mask])
    return prior_loss, zero_loss


def anchor_loss(model, matrix):
    scale = functional.softplus(model.anchor_scale_raw)
    return functional.mse_loss(model.classifier.weight.transpose(0, 1), matrix * scale)


def structural_losses(concepts, balance_target: float):
    sparse_loss = concepts.abs().mean()
    centered = concepts - concepts.mean(dim=0, keepdim=True)
    normalized = centered / (centered.std(dim=0, keepdim=True).clamp_min(1e-6))
    correlation = normalized.transpose(0, 1).matmul(normalized) / max(1, concepts.shape[0])
    identity = torch.eye(concepts.shape[1], device=concepts.device)
    decorrelation_loss = functional.mse_loss(correlation, identity)
    balance_loss = functional.mse_loss(concepts.mean(dim=0), torch.full((concepts.shape[1],), balance_target, device=concepts.device))
    return sparse_loss, decorrelation_loss, balance_loss


def compute_training_loss(outputs, labels, model, variant, matrix, args):
    classification_loss = functional.cross_entropy(outputs["logits"], labels)
    total_loss = classification_loss
    loss_values = {"classification_loss": float(classification_loss.detach().cpu())}
    if variant["type"] == "concept":
        prior_loss, zero_loss = prior_losses(outputs["concepts"], labels, matrix, args.high_concept_target, args.low_concept_target, args.neutral_concept_target)
        classifier_anchor_loss = anchor_loss(model, matrix)
        sparse_loss, decorrelation_loss, balance_loss = structural_losses(outputs["concepts"], args.balance_target)
        total_loss = total_loss + variant["prior_weight"] * prior_loss
        total_loss = total_loss + variant["zero_weight"] * zero_loss
        total_loss = total_loss + variant["anchor_weight"] * classifier_anchor_loss
        total_loss = total_loss + variant["sparse_weight"] * sparse_loss
        total_loss = total_loss + variant["decorrelation_weight"] * decorrelation_loss
        total_loss = total_loss + variant["balance_weight"] * balance_loss
        loss_values.update({
            "prior_loss": float(prior_loss.detach().cpu()),
            "zero_loss": float(zero_loss.detach().cpu()),
            "anchor_loss": float(classifier_anchor_loss.detach().cpu()),
            "sparse_loss": float(sparse_loss.detach().cpu()),
            "decorrelation_loss": float(decorrelation_loss.detach().cpu()),
            "balance_loss": float(balance_loss.detach().cpu()),
        })
    loss_values["total_loss"] = float(total_loss.detach().cpu())
    return total_loss, loss_values


def multiclass_auc(labels, probabilities, class_count: int) -> float:
    try:
        if class_count == 2:
            return float(roc_auc_score(labels, probabilities[:, 1]))
        return float(roc_auc_score(labels, probabilities, multi_class="ovr", average="macro"))
    except Exception:
        return float("nan")


def metric_summary(labels, probabilities, class_count: int) -> Dict[str, float]:
    predictions = probabilities.argmax(axis=1)
    return {
        "accuracy": float(accuracy_score(labels, predictions) * 100.0),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0) * 100.0),
        "macro_auc": multiclass_auc(labels, probabilities, class_count),
    }


def train_one_epoch(model, loader, optimizer, device, variant, matrix, args):
    model.train()
    total_loss = 0.0
    total_count = 0
    correct = 0
    for images, labels, _ in loader:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        loss, _ = compute_training_loss(outputs, labels, model, variant, matrix, args)
        loss.backward()
        optimizer.step()
        batch_count = labels.numel()
        total_loss += float(loss.detach().cpu()) * batch_count
        total_count += batch_count
        correct += int((outputs["logits"].argmax(dim=1) == labels).sum().detach().cpu())
    return {"loss": total_loss / max(1, total_count), "accuracy": 100.0 * correct / max(1, total_count)}


def evaluate_model(model, loader, device, class_count: int):
    model.eval()
    labels_all = []
    probabilities_all = []
    predictions_all = []
    indices_all = []
    concepts_all = []
    with torch.no_grad():
        for images, labels, indices in loader:
            images = images.to(device)
            outputs = model(images)
            probabilities = functional.softmax(outputs["logits"], dim=1).detach().cpu().numpy()
            labels_np = labels.numpy()
            labels_all.append(labels_np)
            probabilities_all.append(probabilities)
            predictions_all.append(probabilities.argmax(axis=1))
            indices_all.append(indices.numpy())
            if "concepts" in outputs:
                concepts_all.append(outputs["concepts"].detach().cpu().numpy())
    labels_array = np.concatenate(labels_all, axis=0)
    probabilities_array = np.concatenate(probabilities_all, axis=0)
    predictions_array = np.concatenate(predictions_all, axis=0)
    indices_array = np.concatenate(indices_all, axis=0)
    concepts_array = np.concatenate(concepts_all, axis=0) if concepts_all else None
    return {
        "labels": labels_array,
        "probabilities": probabilities_array,
        "predictions": predictions_array,
        "indices": indices_array,
        "concepts": concepts_array,
        "metrics": metric_summary(labels_array, probabilities_array, class_count),
    }


def save_predictions(path: Path, evaluation, class_names: List[str], concept_names: List[str] | None):
    rows = []
    labels = evaluation["labels"]
    predictions = evaluation["predictions"]
    probabilities = evaluation["probabilities"]
    concepts = evaluation["concepts"]
    for i in range(len(labels)):
        row = {"index": int(evaluation["indices"][i]), "label": int(labels[i]), "prediction": int(predictions[i]), "label_name": class_names[int(labels[i])], "prediction_name": class_names[int(predictions[i])]}
        for class_index, class_name in enumerate(class_names):
            row[f"probability_{class_index}_{class_name}"] = float(probabilities[i, class_index])
        if concepts is not None and concept_names is not None:
            for concept_index, concept_name in enumerate(concept_names):
                row[f"concept_{concept_index}_{concept_name}"] = float(concepts[i, concept_index])
        rows.append(row)
    write_csv(path, rows)


def run_training(args, dataset_name: str, fold: int, variant: Dict, noisy_labels: Sequence[int] | None, run_name: str, max_per_class: int):
    output_dir = Path(args.output_dir) / "runs" / run_name / dataset_name / f"fold_{fold}" / variant["key"]
    metrics_path = output_dir / "metrics.json"
    checkpoint_path = output_dir / "best_model.pt"
    if metrics_path.exists() and checkpoint_path.exists() and not args.force:
        return read_json(metrics_path)
    set_random_seed(args.seed + fold)
    train_dataset, train_evaluation_dataset, validation_dataset = create_datasets(Path(args.data_root), dataset_name, fold, args.image_size, max_per_class=max_per_class, noisy_labels=noisy_labels)
    class_names = DATASET_SETTINGS[dataset_name]["classes"]
    concept_names = DATASET_SETTINGS[dataset_name]["concepts"]
    class_count = len(class_names)
    concept_count = len(concept_names)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    matrix = torch.tensor(DATASET_SETTINGS[dataset_name]["matrix"], dtype=torch.float32, device=device)
    model = build_model(variant, class_count, concept_count, args.concept_temperature).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.learning_rate, momentum=args.momentum, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    train_loader = make_loader(train_dataset, args.batch_size, True, args.num_workers)
    validation_loader = make_loader(validation_dataset, args.validation_batch_size, False, args.num_workers)
    best_score = -1.0
    best_metrics = None
    history_rows = []
    create_directory(output_dir)
    for epoch in range(args.epochs):
        training_result = train_one_epoch(model, train_loader, optimizer, device, variant, matrix, args)
        validation_result = evaluate_model(model, validation_loader, device, class_count)
        scheduler.step()
        validation_metrics = validation_result["metrics"]
        row = {"epoch": epoch + 1, "train_loss": training_result["loss"], "train_accuracy": training_result["accuracy"], **{f"validation_{key}": value for key, value in validation_metrics.items()}}
        history_rows.append(row)
        score = validation_metrics["macro_f1"]
        if score > best_score:
            best_score = score
            best_metrics = validation_metrics
            torch.save({"model_state": model.state_dict(), "variant": variant, "dataset": dataset_name, "fold": fold, "class_names": class_names, "concept_names": concept_names}, checkpoint_path)
        print(f"{run_name} {dataset_name} fold {fold} {variant['key']} epoch {epoch + 1}/{args.epochs} validation_f1={validation_metrics['macro_f1']:.3f}", flush=True)
    write_csv(output_dir / "history.csv", history_rows)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    final_validation = evaluate_model(model, validation_loader, device, class_count)
    train_evaluation_loader = make_loader(train_evaluation_dataset, args.validation_batch_size, False, args.num_workers)
    final_training = evaluate_model(model, train_evaluation_loader, device, class_count)
    save_predictions(output_dir / "validation_predictions.csv", final_validation, class_names, concept_names if variant["type"] == "concept" else None)
    save_predictions(output_dir / "training_predictions.csv", final_training, class_names, concept_names if variant["type"] == "concept" else None)
    summary = {
        "dataset": dataset_name,
        "fold": fold,
        "run_name": run_name,
        "variant": variant["key"],
        "variant_name": variant["name"],
        "model_type": variant["type"],
        "epochs": args.epochs,
        "best_validation_macro_f1": best_score,
        "validation_accuracy": final_validation["metrics"]["accuracy"],
        "validation_macro_f1": final_validation["metrics"]["macro_f1"],
        "validation_macro_auc": final_validation["metrics"]["macro_auc"],
    }
    write_json(metrics_path, summary)
    return summary


def load_trained_model(args, dataset_name: str, fold: int, variant: Dict, run_name: str):
    class_count = len(DATASET_SETTINGS[dataset_name]["classes"])
    concept_count = len(DATASET_SETTINGS[dataset_name]["concepts"])
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model = build_model(variant, class_count, concept_count, args.concept_temperature).to(device)
    checkpoint_path = Path(args.output_dir) / "runs" / run_name / dataset_name / f"fold_{fold}" / variant["key"] / "best_model.pt"
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, device


def class_activation_profile(concepts: np.ndarray, labels: np.ndarray, class_count: int):
    profile = np.zeros((concepts.shape[1], class_count), dtype=np.float64)
    for class_index in range(class_count):
        mask = labels == class_index
        profile[:, class_index] = concepts[mask].mean(axis=0)
    return profile


def centered_alignment(profile_row, matrix_row):
    a = np.asarray(profile_row, dtype=np.float64)
    b = np.asarray(matrix_row, dtype=np.float64)
    a = a - a.mean()
    b = b - b.mean()
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if denominator <= 1e-12:
        return float("nan")
    return float(np.dot(a, b) / denominator)


def compute_alignment_rows(args, dataset_name: str, fold: int, variant: Dict):
    predictions = read_csv(Path(args.output_dir) / "runs" / "clean" / dataset_name / f"fold_{fold}" / variant["key"] / "validation_predictions.csv")
    concept_names = DATASET_SETTINGS[dataset_name]["concepts"]
    class_names = DATASET_SETTINGS[dataset_name]["classes"]
    matrix = np.asarray(DATASET_SETTINGS[dataset_name]["matrix"], dtype=np.float64)
    labels = np.asarray([int(row["label"]) for row in predictions], dtype=np.int64)
    concepts = np.asarray([[float(row[f"concept_{concept_index}_{concept_name}"]) for concept_index, concept_name in enumerate(concept_names)] for row in predictions], dtype=np.float64)
    profile = class_activation_profile(concepts, labels, len(class_names))
    rows = []
    for concept_index, concept_name in enumerate(concept_names):
        rows.append({"dataset": dataset_name, "fold": fold, "variant": variant["key"], "concept_index": concept_index, "concept_name": concept_name, "alignment": centered_alignment(profile[concept_index], matrix[concept_index])})
    return rows, profile


def evaluate_intervention(args, dataset_name: str, fold: int, variant: Dict, budget: float, mode: str):
    model, device = load_trained_model(args, dataset_name, fold, variant, "clean")
    _, _, validation_dataset = create_datasets(Path(args.data_root), dataset_name, fold, args.image_size, max_per_class=args.max_per_class)
    loader = make_loader(validation_dataset, args.validation_batch_size, False, args.num_workers)
    class_count = len(DATASET_SETTINGS[dataset_name]["classes"])
    evaluation = evaluate_model(model, loader, device, class_count)
    labels = evaluation["labels"]
    base_probabilities = evaluation["probabilities"]
    concepts = evaluation["concepts"]
    order = np.argsort(-base_probabilities.max(axis=1))
    selected = order[::-1][:max(1, int(round(len(labels) * budget)))]
    edited = concepts.copy()
    matrix = np.asarray(DATASET_SETTINGS[dataset_name]["matrix"], dtype=np.float64)
    random_state = np.random.RandomState(args.seed + fold + int(budget * 1000))
    for index in selected:
        class_index = int(labels[index])
        for concept_index in range(matrix.shape[0]):
            direction = matrix[concept_index, class_index]
            if direction == 0:
                continue
            if mode == "prior_guided":
                edited[index, concept_index] = args.high_concept_target if direction > 0 else args.low_concept_target
            elif mode == "adversarial":
                edited[index, concept_index] = args.low_concept_target if direction > 0 else args.high_concept_target
            elif mode == "random":
                edited[index, concept_index] = args.high_concept_target if random_state.rand() >= 0.5 else args.low_concept_target
    with torch.no_grad():
        concept_tensor = torch.tensor(edited, dtype=torch.float32, device=device)
        logits = model.classifier(concept_tensor)
        new_probabilities = functional.softmax(logits, dim=1).detach().cpu().numpy()
    base_metrics = metric_summary(labels, base_probabilities, class_count)
    new_metrics = metric_summary(labels, new_probabilities, class_count)
    base_errors = base_probabilities.argmax(axis=1) != labels
    new_errors = new_probabilities.argmax(axis=1) != labels
    return {
        "dataset": dataset_name,
        "fold": fold,
        "variant": variant["key"],
        "mode": mode,
        "budget": budget,
        "delta_accuracy": new_metrics["accuracy"] - base_metrics["accuracy"],
        "delta_macro_f1": new_metrics["macro_f1"] - base_metrics["macro_f1"],
        "net_error_reduction": int(base_errors.sum() - new_errors.sum()),
    }


def class_dependent_target(dataset_name: str, label: int) -> int:
    if dataset_name == "dscc":
        return {0: 2, 1: 0, 2: 0}[int(label)]
    return {0: 1, 1: 0, 2: 3, 3: 2, 4: 3}[int(label)]


def create_noisy_labels(labels: Sequence[int], dataset_name: str, noise_rate: float, seed: int):
    labels_array = np.asarray(labels, dtype=np.int64)
    noisy = labels_array.copy()
    corrupted = np.zeros(len(labels_array), dtype=np.int64)
    random_state = np.random.RandomState(seed)
    for class_index in np.unique(labels_array):
        indices = np.where(labels_array == class_index)[0]
        random_state.shuffle(indices)
        count = int(round(len(indices) * noise_rate))
        chosen = indices[:count]
        for sample_index in chosen:
            new_label = class_dependent_target(dataset_name, int(labels_array[sample_index]))
            noisy[sample_index] = new_label
            corrupted[sample_index] = int(new_label != labels_array[sample_index])
    return noisy.tolist(), corrupted


def precision_at_fraction(labels, scores, fraction: float):
    count = max(1, int(round(len(labels) * fraction)))
    selected = np.argsort(-scores)[:count]
    return float(np.asarray(labels)[selected].mean() * 100.0)


def entropy_scores(probabilities):
    clipped = np.clip(probabilities, 1e-12, 1.0)
    return -(clipped * np.log(clipped)).sum(axis=1)


def concept_mismatch_scores(concepts, noisy_labels, matrix, high_value: float, low_value: float, neutral_value: float):
    all_scores = np.zeros(len(noisy_labels), dtype=np.float64)
    nonzero_scores = np.zeros(len(noisy_labels), dtype=np.float64)
    for index, noisy_label in enumerate(noisy_labels):
        direction = matrix[:, int(noisy_label)]
        target_all = np.where(direction > 0, high_value, np.where(direction < 0, low_value, neutral_value))
        all_scores[index] = np.mean(np.abs(concepts[index] - target_all))
        mask = direction != 0
        if mask.any():
            target_nonzero = np.where(direction[mask] > 0, high_value, low_value)
            nonzero_scores[index] = np.mean(np.abs(concepts[index, mask] - target_nonzero))
    return all_scores, nonzero_scores


def compute_audit_rows(args, dataset_name: str, fold: int, variant: Dict, noise_rate: float, corrupted):
    predictions = read_csv(Path(args.output_dir) / "runs" / f"noise_{int(noise_rate * 100)}" / dataset_name / f"fold_{fold}" / variant["key"] / "training_predictions.csv")
    class_names = DATASET_SETTINGS[dataset_name]["classes"]
    probabilities = np.asarray([[float(row[f"probability_{class_index}_{class_name}"]) for class_index, class_name in enumerate(class_names)] for row in predictions], dtype=np.float64)
    scores = {
        "confidence": 1.0 - probabilities.max(axis=1),
        "entropy": entropy_scores(probabilities),
    }
    if variant["type"] == "concept":
        concept_names = DATASET_SETTINGS[dataset_name]["concepts"]
        concepts = np.asarray([[float(row[f"concept_{concept_index}_{concept_name}"]) for concept_index, concept_name in enumerate(concept_names)] for row in predictions], dtype=np.float64)
        noisy_labels = np.asarray([int(row["label"]) for row in predictions], dtype=np.int64)
        matrix = np.asarray(DATASET_SETTINGS[dataset_name]["matrix"], dtype=np.float64)
        all_scores, nonzero_scores = concept_mismatch_scores(concepts, noisy_labels, matrix, args.high_concept_target, args.low_concept_target, args.neutral_concept_target)
        scores["concept_all_l1"] = all_scores
        scores["concept_nonzero_l1"] = nonzero_scores
    rows = []
    for score_name, score_values in scores.items():
        rows.append({
            "dataset": dataset_name,
            "fold": fold,
            "variant": variant["key"],
            "noise_rate": noise_rate,
            "score": score_name,
            "precision_at_5_percent": precision_at_fraction(corrupted, score_values, 0.05),
            "precision_at_10_percent": precision_at_fraction(corrupted, score_values, 0.10),
            "precision_at_20_percent": precision_at_fraction(corrupted, score_values, 0.20),
        })
    return rows


def numeric_value(row: Dict, key: str):
    try:
        return float(row[key])
    except Exception:
        return float("nan")


def aggregate_by_keys(rows: List[Dict], keys: List[str], value_names: List[str]):
    groups = {}
    for row in rows:
        group_key = tuple(row[key] for key in keys)
        groups.setdefault(group_key, []).append(row)
    output = []
    for group_key, group_rows in sorted(groups.items()):
        row = {key: value for key, value in zip(keys, group_key)}
        for value_name in value_names:
            values = [numeric_value(item, value_name) for item in group_rows]
            mean, std = finite_mean_std(values)
            row[f"{value_name}_mean"] = mean
            row[f"{value_name}_std"] = std
            row[f"{value_name}_mean_std"] = format_mean_std(values, 1)
        output.append(row)
    return output


def run_clean_experiments(args, folds: List[int], max_per_class: int):
    rows = []
    for dataset_name in ["dscc", "sip"]:
        for fold in folds:
            for variant in MODEL_VARIANTS:
                rows.append(run_training(args, dataset_name, fold, variant, None, "clean", max_per_class))
    write_csv(Path(args.output_dir) / "tables" / "clean_raw.csv", rows)
    write_csv(Path(args.output_dir) / "tables" / "clean_summary.csv", aggregate_by_keys(rows, ["dataset", "variant", "variant_name"], ["validation_accuracy", "validation_macro_f1", "validation_macro_auc"]))


def run_alignment_and_profiles(args, folds: List[int]):
    alignment_rows = []
    profile_rows = []
    for dataset_name in ["dscc", "sip"]:
        class_names = DATASET_SETTINGS[dataset_name]["classes"]
        concept_names = DATASET_SETTINGS[dataset_name]["concepts"]
        for fold in folds:
            for variant in [item for item in MODEL_VARIANTS if item["type"] == "concept"]:
                rows, profile = compute_alignment_rows(args, dataset_name, fold, variant)
                alignment_rows.extend(rows)
                if variant["key"] == "cytoprobe":
                    for concept_index, concept_name in enumerate(concept_names):
                        for class_index, class_name in enumerate(class_names):
                            profile_rows.append({"dataset": dataset_name, "fold": fold, "concept_index": concept_index, "concept_name": concept_name, "class_index": class_index, "class_name": class_name, "activation": profile[concept_index, class_index]})
    write_csv(Path(args.output_dir) / "tables" / "concept_alignment_raw.csv", alignment_rows)
    write_csv(Path(args.output_dir) / "tables" / "concept_alignment_summary.csv", aggregate_by_keys(alignment_rows, ["dataset", "variant", "concept_index", "concept_name"], ["alignment"]))
    write_csv(Path(args.output_dir) / "tables" / "activation_profiles_raw.csv", profile_rows)
    write_csv(Path(args.output_dir) / "tables" / "activation_profiles_summary.csv", aggregate_by_keys(profile_rows, ["dataset", "concept_index", "concept_name", "class_index", "class_name"], ["activation"]))


def run_intervention_experiments(args, folds: List[int]):
    rows = []
    selected_variants = [variant for variant in MODEL_VARIANTS if variant["type"] == "concept"]
    for dataset_name in ["dscc", "sip"]:
        for fold in folds:
            for variant in selected_variants:
                budgets = [0.20]
                modes = ["prior_guided"]
                if variant["key"] == "cytoprobe":
                    budgets = [0.10, 0.20]
                    modes = ["prior_guided", "random", "adversarial"]
                for budget in budgets:
                    for mode in modes:
                        rows.append(evaluate_intervention(args, dataset_name, fold, variant, budget, mode))
    write_csv(Path(args.output_dir) / "tables" / "intervention_raw.csv", rows)
    write_csv(Path(args.output_dir) / "tables" / "intervention_summary.csv", aggregate_by_keys(rows, ["dataset", "variant", "mode", "budget"], ["delta_accuracy", "delta_macro_f1", "net_error_reduction"]))


def run_label_auditing(args, folds: List[int], max_per_class: int):
    audit_rows = []
    for dataset_name in ["dscc", "sip"]:
        for fold in folds:
            train_dir, _ = fold_directories(Path(args.data_root), dataset_name, fold)
            indices = limited_indices(train_dir, max_per_class)
            base_dataset = ImageFolderSubsetWithLabels(train_dir, None, indices=indices)
            original_labels = base_dataset.original_labels
            for noise_rate in [0.20, 0.30]:
                noisy_labels, corrupted = create_noisy_labels(original_labels, dataset_name, noise_rate, args.seed + fold + int(noise_rate * 100))
                variants = [MODEL_VARIANTS[0], MODEL_VARIANTS[1]]
                if abs(noise_rate - 0.30) < 1e-12:
                    variants = MODEL_VARIANTS
                for variant in variants:
                    run_training(args, dataset_name, fold, variant, noisy_labels, f"noise_{int(noise_rate * 100)}", max_per_class)
                    audit_rows.extend(compute_audit_rows(args, dataset_name, fold, variant, noise_rate, corrupted))
    write_csv(Path(args.output_dir) / "tables" / "label_auditing_raw.csv", audit_rows)
    write_csv(Path(args.output_dir) / "tables" / "label_auditing_summary.csv", aggregate_by_keys(audit_rows, ["dataset", "variant", "noise_rate", "score"], ["precision_at_5_percent", "precision_at_10_percent", "precision_at_20_percent"]))


def run_ablation_table(args):
    clean_rows = read_csv(Path(args.output_dir) / "tables" / "clean_summary.csv")
    alignment_rows = read_csv(Path(args.output_dir) / "tables" / "concept_alignment_summary.csv")
    intervention_rows = read_csv(Path(args.output_dir) / "tables" / "intervention_summary.csv")
    audit_rows = read_csv(Path(args.output_dir) / "tables" / "label_auditing_summary.csv")
    output = []
    for dataset_name in ["dscc", "sip"]:
        for variant in [item for item in MODEL_VARIANTS if item["type"] == "concept"]:
            clean_match = next(row for row in clean_rows if row["dataset"] == dataset_name and row["variant"] == variant["key"])
            alignment_matches = [row for row in alignment_rows if row["dataset"] == dataset_name and row["variant"] == variant["key"]]
            alignment_values = [numeric_value(row, "alignment_mean") for row in alignment_matches]
            intervention_match = next(row for row in intervention_rows if row["dataset"] == dataset_name and row["variant"] == variant["key"] and row["mode"] == "prior_guided" and abs(float(row["budget"]) - 0.20) < 1e-12)
            audit_candidates = [row for row in audit_rows if row["dataset"] == dataset_name and row["variant"] == variant["key"] and abs(float(row["noise_rate"]) - 0.30) < 1e-12 and row["score"] in ["concept_all_l1", "concept_nonzero_l1"]]
            audit_best = max(audit_candidates, key=lambda row: numeric_value(row, "precision_at_5_percent_mean"))
            alignment_mean, alignment_std = finite_mean_std(alignment_values)
            output.append({
                "dataset": dataset_name,
                "variant": variant["key"],
                "variant_name": variant["name"],
                "accuracy": clean_match["validation_accuracy_mean_std"],
                "macro_f1": clean_match["validation_macro_f1_mean_std"],
                "macro_auc": clean_match["validation_macro_auc_mean_std"],
                "alignment": f"{alignment_mean:.3f}±{alignment_std:.3f}",
                "intervention_delta_accuracy_at_20_percent": intervention_match["delta_accuracy_mean_std"],
                "intervention_delta_macro_f1_at_20_percent": intervention_match["delta_macro_f1_mean_std"],
                "audit_best_score": audit_best["score"],
                "audit_precision_at_5_percent": audit_best["precision_at_5_percent_mean_std"],
            })
    write_csv(Path(args.output_dir) / "tables" / "ablation_summary.csv", output)


def validate_inputs(args, folds: List[int]) -> None:
    for dataset_name in ["dscc", "sip"]:
        for fold in folds:
            check_dataset(Path(args.data_root), dataset_name, fold, args.image_size)


def run_all(args):
    folds = parse_folds(args.folds)
    validate_inputs(args, folds)
    max_per_class = args.max_per_class
    run_clean_experiments(args, folds, max_per_class)
    run_alignment_and_profiles(args, folds)
    run_intervention_experiments(args, folds)
    run_label_auditing(args, folds, max_per_class)
    run_ablation_table(args)


def run_smoke_test(args):
    original_values = {"folds": args.folds, "epochs": args.epochs, "batch_size": args.batch_size, "validation_batch_size": args.validation_batch_size, "num_workers": args.num_workers, "max_per_class": args.max_per_class, "output_dir": args.output_dir, "force": args.force}
    args.folds = str(parse_folds(args.folds)[0])
    args.epochs = 1
    args.batch_size = min(args.batch_size, 4)
    args.validation_batch_size = min(args.validation_batch_size, 4)
    args.num_workers = 0
    args.max_per_class = 3
    args.output_dir = str(Path(args.output_dir) / "smoke_test")
    args.force = True
    run_all(args)
    for key, value in original_values.items():
        setattr(args, key, value)
    print("Smoke test completed.", flush=True)


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default="datasets")
    parser.add_argument("--output_dir", default="outputs_cytoprobe_resnet18_paper_tables")
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--validation_batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--learning_rate", type=float, default=0.002)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--concept_temperature", type=float, default=2.0)
    parser.add_argument("--high_concept_target", type=float, default=0.85)
    parser.add_argument("--low_concept_target", type=float, default=0.15)
    parser.add_argument("--neutral_concept_target", type=float, default=0.35)
    parser.add_argument("--balance_target", type=float, default=0.35)
    parser.add_argument("--max_per_class", type=int, default=0)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def main():
    args = parse_arguments()
    if args.smoke:
        run_smoke_test(args)
    else:
        run_all(args)


if __name__ == "__main__":
    main()
