import argparse
import random
import time
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm
import train_temporal_association as v1

ROOT = v1.ROOT
OUTPUT_ROOT = v1.OUTPUT_ROOT
MODELS = OUTPUT_ROOT / "models"
RESULTS = OUTPUT_ROOT / "results/temporal_cnn_gru_v2"
MODELS.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

CHECKPOINT = MODELS / "temporal_cnn_gru_v2.pt"
LATEST_CHECKPOINT = MODELS / "temporal_cnn_gru_v2_latest.pt"

SEED = 42
CROP_SIZE = 256
CONTEXT_FRAMES = 2
BATCH_SIZE = 8
NUM_WORKERS = 2
MAX_EPOCHS = 50
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 7
EMBEDDING_DIM = 128
HIDDEN_DIM = 128
DROPOUT = 0.3
PAIR_CHUNK_SIZE = 128
FEATURE_SIZE = 16
DEVICE = v1.DEVICE
KEYS = v1.KEYS
EXPECTED_DIVISIONS = v1.EXPECTED_DIVISIONS


def atomic_save(state, path):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


class MotherGroupDataset(Dataset):
    def __init__(self, candidates, frame_lookup, mask_lookup, minimum, maximum, augment=False):
        self.candidates = candidates.reset_index(drop=True)
        self.groups = list(self.candidates.groupby(KEYS, sort=False).indices.values())
        self.frame_lookup = frame_lookup
        self.mask_lookup = mask_lookup
        self.minimum = minimum
        self.maximum = maximum
        self.augment = augment

    def __len__(self):
        return len(self.groups)

    def target_mask(self, data, colony, mother_id, track_id, frame):
        observation = self.mask_lookup.get((colony, mother_id, track_id, frame))
        empty = np.zeros((CROP_SIZE, CROP_SIZE), dtype=bool)

        if observation is None:
            return empty

        label_id, status = observation

        if status not in v1.VALID_MASK_STATUSES:
            return empty

        indices = np.flatnonzero(data["label_ids"] == label_id)

        if len(indices) != 1:
            return empty

        return data["masks"][indices[0]].astype(bool) & data["valid"].astype(bool)

    def __getitem__(self, index):
        indices = self.groups[index]
        group = self.candidates.iloc[indices]
        row = group.iloc[0]
        colony = row["colony"]
        mother_id = int(row["mother_id"])
        mother_frame = int(row["mother_frame"])
        first_frame = int(row["sequence_start"])
        last_frame = int(row["sequence_end"])

        daughter_frames = {}

        for role in ["daughter_1", "daughter_2"]:
            for track_id, frame in zip(group[f"{role}_id"], group[f"{role}_frame"]):
                track_id, frame = int(track_id), int(frame)

                if track_id in daughter_frames and daughter_frames[track_id] != frame:
                    raise ValueError(f"Inconsistent daughter start frame: {track_id}")

                daughter_frames[track_id] = frame

        daughter_ids = sorted(daughter_frames)
        track_ids = [mother_id] + daughter_ids
        track_lookup = {track_id: i for i, track_id in enumerate(track_ids)}

        pair_indices = np.array([(track_lookup[int(a)], track_lookup[int(b)]) for a, b in zip(group["daughter_1_id"], group["daughter_2_id"])], dtype=np.int64)

        images = []
        masks = []

        for frame in range(first_frame, last_frame + 1):
            path = self.frame_lookup[(colony, mother_id, frame)]
            data = v1.load_frame(path)
            valid = data["valid"].astype(bool)

            fluorescence = data["fluorescence"].astype(np.float32)
            fluorescence = np.clip((fluorescence - self.minimum) / (self.maximum - self.minimum), 0.0, 1.0)
            fluorescence[~valid] = 0.0

            foreground = data["foreground"].astype(bool) & valid
            images.append(np.stack([fluorescence, foreground], axis=0).astype(np.float32))

            frame_masks = np.zeros((len(track_ids), CROP_SIZE, CROP_SIZE), dtype=bool)

            if mother_frame - CONTEXT_FRAMES <= frame <= mother_frame:
                frame_masks[0] = self.target_mask(data, colony, mother_id, mother_id, frame)

            for i, track_id in enumerate(daughter_ids, start=1):
                start = daughter_frames[track_id]

                if start <= frame <= start + CONTEXT_FRAMES:
                    frame_masks[i] = self.target_mask(data, colony, mother_id, track_id, frame)

            masks.append(frame_masks)

        images = np.stack(images)
        masks = np.stack(masks)

        if self.augment:
            rotation = random.randint(0, 3)
            images = np.rot90(images, rotation, axes=(-2, -1))
            masks = np.rot90(masks, rotation, axes=(-2, -1))

            if random.random() < 0.5:
                images = np.flip(images, axis=-1)
                masks = np.flip(masks, axis=-1)

            if random.random() < 0.5:
                images = np.flip(images, axis=-2)
                masks = np.flip(masks, axis=-2)

        masks = torch.from_numpy(np.ascontiguousarray(masks))
        timepoints, tracks, height, width = masks.shape
        flat_masks = masks.reshape(timepoints * tracks, 1, height, width).float()

        pooled_masks = F.avg_pool2d(flat_masks, kernel_size=CROP_SIZE // FEATURE_SIZE)
        pooled_masks = pooled_masks.reshape(timepoints, tracks, FEATURE_SIZE, FEATURE_SIZE)

        areas = masks.sum(dim=(-2, -1)).float()
        y_coordinates = torch.linspace(-1.0, 1.0, CROP_SIZE)
        x_coordinates = torch.linspace(-1.0, 1.0, CROP_SIZE)

        centroid_y = (masks.sum(dim=-1).float() * y_coordinates).sum(dim=-1) / areas.clamp_min(1)
        centroid_x = (masks.sum(dim=-2).float() * x_coordinates).sum(dim=-1) / areas.clamp_min(1)

        visibility = (areas > 0).float()
        normalized_area = torch.log1p(areas) / np.log1p(CROP_SIZE * CROP_SIZE)
        geometry = torch.stack([centroid_y, centroid_x, normalized_area, visibility], dim=-1)

        return {
            "images": torch.from_numpy(np.ascontiguousarray(images)),
            "masks": pooled_masks,
            "geometry": geometry,
            "pairs": torch.from_numpy(pair_indices),
            "labels": torch.tensor(group["label"].to_numpy(), dtype=torch.float32),
            "indices": torch.tensor(indices, dtype=torch.long)
        }


def collate_groups(batch):
    return batch


def make_loader(dataset, batch_size, shuffle, num_workers):
    kwargs = {"dataset": dataset, "batch_size": batch_size, "shuffle": shuffle, "num_workers": num_workers, "collate_fn": collate_groups, "pin_memory": DEVICE.type == "cuda"}

    if num_workers > 0:
        kwargs.update({"persistent_workers": True, "prefetch_factor": 1})

    return DataLoader(**kwargs)


class SharedFrameEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        in_channels = 2

        for out_channels in [16, 32, 64, 128]:
            layers.extend([nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True), nn.MaxPool2d(2)])
            in_channels = out_channels

        self.features = nn.Sequential(*layers)

    def forward(self, images):
        return self.features(images)


class MotherCentricAssociationModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = SharedFrameEncoder()
        self.context_projection = nn.Sequential(nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(), nn.Linear(128 * 4 * 4, EMBEDDING_DIM), nn.ReLU(inplace=True))
        self.track_projection = nn.Sequential(nn.Linear(128 + 4, EMBEDDING_DIM), nn.ReLU(inplace=True))
        self.pair_projection = nn.Sequential(nn.Linear(4 * EMBEDDING_DIM + 8, EMBEDDING_DIM), nn.ReLU(inplace=True))
        self.gru = nn.GRU(input_size=EMBEDDING_DIM, hidden_size=HIDDEN_DIM, num_layers=1, batch_first=True)
        self.classifier = nn.Sequential(nn.Linear(HIDDEN_DIM, 64), nn.ReLU(inplace=True), nn.Dropout(DROPOUT), nn.Linear(64, 1))

    def encode_tracks(self, features, masks, geometry):
        timepoints, channels, height, width = features.shape
        flattened_features = features.flatten(2).transpose(1, 2)
        weights = masks.flatten(2)
        mass = weights.sum(dim=-1, keepdim=True)
        pooled = torch.bmm(weights, flattened_features) / mass.clamp_min(1e-6)

        tracks = self.track_projection(torch.cat([pooled, geometry], dim=-1))
        tracks = tracks * geometry[..., 3:4]

        return tracks

    def score_pairs(self, context, tracks, geometry, pairs):
        daughter_a = tracks[:, pairs[:, 0]]
        daughter_b = tracks[:, pairs[:, 1]]
        mother = tracks[:, 0:1].expand(-1, len(pairs), -1)
        context = context[:, None].expand(-1, len(pairs), -1)

        geometry_a = geometry[:, pairs[:, 0]]
        geometry_b = geometry[:, pairs[:, 1]]

        pair_features = torch.cat([context, mother, daughter_a + daughter_b, torch.abs(daughter_a - daughter_b), geometry_a + geometry_b, torch.abs(geometry_a - geometry_b)], dim=-1)

        embeddings = self.pair_projection(pair_features).transpose(0, 1).contiguous()
        _, hidden = self.gru(embeddings)

        return self.classifier(hidden[-1]).squeeze(-1)

    def forward(self, images, masks, geometry, pairs):
        features = self.encoder(images)
        context = self.context_projection(features)
        tracks = self.encode_tracks(features, masks, geometry)

        scores = []

        for start in range(0, len(pairs), PAIR_CHUNK_SIZE):
            chunk = pairs[start:start + PAIR_CHUNK_SIZE]
            scores.append(self.score_pairs(context, tracks, geometry, chunk))

        return torch.cat(scores)


def move_group(group):
    return {key: value.to(DEVICE, non_blocking=True) if key != "indices" else value for key, value in group.items()}


def forward_group(model, group):
    return model(group["images"], group["masks"], group["geometry"], group["pairs"])


def listwise_loss(logits, labels):
    known = labels >= 0
    positives = labels == 1

    if not positives.any():
        return None

    if not (labels == 0).any():
        return None

    denominator = torch.logsumexp(logits[known], dim=0)
    numerator = torch.logsumexp(logits[positives], dim=0)

    return denominator - numerator


def inspect_training_groups(train):
    counts = train.groupby(KEYS)["label"].agg(positives=lambda x: (x == 1).sum(), negatives=lambda x: (x == 0).sum())

    print("\nTraining mother groups:")
    print(f"Total groups: {len(counts):,}")
    print(f"Groups without positives: {(counts['positives'] == 0).sum():,}")
    print(f"Groups without negatives: {(counts['negatives'] == 0).sum():,}")
    print(f"Groups with multiple positives: {(counts['positives'] > 1).sum():,}")

    eligible = counts[(counts["positives"] > 0) & (counts["negatives"] > 0)].reset_index()[KEYS]
    train = train.merge(eligible, on=KEYS, how="inner")

    print(f"Eligible ranking groups: {len(eligible):,}")
    print(f"Eligible candidate pairs: {len(train):,}")
    print(f"Eligible positives: {(train['label'] == 1).sum():,}")
    print(f"Eligible negatives: {(train['label'] == 0).sum():,}")

    return train


def sanity_check(dataset, model):
    group = dataset[0]

    print("\nMOTHER GROUP SANITY CHECK")

    for key, value in group.items():
        print(f"{key}: shape={tuple(value.shape)}, dtype={value.dtype}")

    print(f"Positive pairs: {(group['labels'] == 1).sum().item()}")
    print(f"Negative pairs: {(group['labels'] == 0).sum().item()}")

    assert torch.isfinite(group["images"]).all()
    assert torch.isfinite(group["geometry"]).all()
    assert group["images"].min() >= 0
    assert group["images"].max() <= 1

    model.eval()
    group = move_group(group)

    with torch.no_grad():
        scores = forward_group(model, group)
        loss = listwise_loss(scores, group["labels"])

        reversed_pairs = group["pairs"].flip(dims=[1])
        reversed_scores = model(group["images"], group["masks"], group["geometry"], reversed_pairs)

    assert scores.shape == group["labels"].shape
    assert torch.isfinite(scores).all()
    assert torch.allclose(scores, reversed_scores, atol=1e-5, rtol=1e-5)
    assert loss is not None
    assert torch.isfinite(loss)

    print(f"Initial ranking loss: {loss.item():.4f}")
    print(f"Score range: {scores.min().item():.4f} to {scores.max().item():.4f}")
    print("Daughter permutation invariance: Passed")
    print("Sanity check passed.")


def train_epoch(model, loader, optimizer, epoch):
    model.train()
    total_loss, total_groups = 0.0, 0
    progress = tqdm(loader, desc=f"Epoch {epoch:02d} train", leave=False)

    for batch in progress:
        optimizer.zero_grad(set_to_none=True)
        batch_size = len(batch)

        for group in batch:
            group = move_group(group)
            logits = forward_group(model, group)
            loss = listwise_loss(logits, group["labels"])

            if loss is None:
                raise RuntimeError("Unexpected ineligible training group")

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite ranking loss")

            (loss / batch_size).backward()

            total_loss += loss.item()
            total_groups += 1

            del group, logits, loss

        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        progress.set_postfix(loss=f"{total_loss / total_groups:.4f}")

    return total_loss / max(total_groups, 1)


def predict(model, loader, description):
    model.eval()

    predictions = np.full(len(loader.dataset.candidates), np.nan, dtype=np.float32)
    total_loss, total_groups = 0.0, 0

    with torch.no_grad():
        for batch in tqdm(loader, desc=description, leave=False):
            for group in batch:
                group = move_group(group)
                logits = forward_group(model, group)

                predictions[group["indices"].numpy()] = logits.cpu().numpy()

                loss = listwise_loss(logits, group["labels"])

                if loss is not None:
                    total_loss += loss.item()
                    total_groups += 1

                del group, logits, loss

    if not np.isfinite(predictions).all():
        raise RuntimeError("Missing or non-finite predictions")

    result = loader.dataset.candidates.copy()
    result["cnn_gru_score"] = predictions

    return result, total_loss / max(total_groups, 1)


def plot_history(history):
    history = pd.DataFrame(history)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history["epoch"], history["train_loss"], label="Training")
    ax.plot(history["epoch"], history["val_loss"], label="Validation")
    ax.set(xlabel="Epoch", ylabel="Listwise ranking loss", title="Mother-centric CNN + GRU")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(RESULTS / "loss.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))

    for metric, label in [("val_top1", "Top-1"), ("val_top3", "Top-3"), ("val_top5", "Top-5"), ("val_top10", "Top-10"), ("val_mrr", "MRR")]:
        ax.plot(history["epoch"], history[metric], label=label)

    ax.set(xlabel="Epoch", ylabel="Ranking performance", title="Validation ranking performance", ylim=(0, 1.02))
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(RESULTS / "ranking.png", dpi=150)
    plt.close(fig)


def evaluate(model, val_loader, test_loader):
    comparison = []
    coverage_results = []
    visible_results = []

    for split, loader in [("val", val_loader), ("test", test_loader)]:
        predictions, loss = predict(model, loader, f"Final {split} evaluation")
        predictions.to_csv(RESULTS / f"{split}_predictions.csv", index=False)

        for score in ["svm_rbf_score", "cnn_gru_score"]:
            metrics = v1.ranking_metrics(predictions, score, EXPECTED_DIVISIONS[split])
            v1.print_metrics(f"{split.upper()} | {score}", metrics)

            comparison.append({"split": split, "model": score, **metrics})

            coverage = v1.evaluate_coverage(predictions, score)
            coverage["split"] = split
            coverage_results.append(coverage)

        visible = v1.fully_visible_comparison(predictions)
        visible["split"] = split
        visible_results.append(visible)

    comparison = pd.DataFrame(comparison)
    coverage_results = pd.concat(coverage_results, ignore_index=True)
    visible_results = pd.concat(visible_results, ignore_index=True)

    comparison.to_csv(RESULTS / "ranking_comparison.csv", index=False)
    coverage_results.to_csv(RESULTS / "coverage_comparison.csv", index=False)
    visible_results.to_csv(RESULTS / "fully_visible_comparison.csv", index=False)

    print("\nFINAL RANKING COMPARISON")
    print(comparison.round(4).to_string(index=False))

    print("\nPERFORMANCE BY GROUND-TRUTH COVERAGE")
    print(coverage_results.round(4).to_string(index=False))

    print("\nFULLY VISIBLE CANDIDATE COMPARISON")
    print(visible_results.round(4).to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--sanity-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    v1.set_seed(SEED)

    print("=" * 70)
    print("MOTHER-CENTRIC TEMPORAL CNN + GRU V2")
    print("=" * 70)
    print(f"Device: {DEVICE}")
    print(f"Crop size: {CROP_SIZE}")
    print(f"Context frames: {CONTEXT_FRAMES}")
    print(f"Mother batch size: {args.batch_size}")
    print(f"DataLoader workers: {args.num_workers}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Weight decay: {WEIGHT_DECAY}")
    print("Loss: Listwise softmax ranking")
    print("Mixed precision: Disabled")
    print(f"Checkpoint directory: {MODELS}")
    print(f"Results directory: {RESULTS}")

    if DEVICE.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    candidates, frame_lookup, mask_lookup = v1.load_indexes()
    candidates = v1.prepare_sequences(candidates, frame_lookup)
    candidates = v1.attach_coverage(candidates, mask_lookup)

    train = candidates[(candidates["split"] == "train") & candidates["label"].isin([0, 1])].copy()
    val = candidates[candidates["split"] == "val"].copy()
    test = candidates[candidates["split"] == "test"].copy()

    assert train["label"].eq(1).sum() == 765
    assert train["label"].eq(0).sum() == 6459
    assert len(val) == 22949
    assert len(test) == 21122

    if args.resume:
        checkpoint = torch.load(LATEST_CHECKPOINT, map_location=DEVICE, weights_only=False)
        minimum, maximum = checkpoint["minimum"], checkpoint["maximum"]
    else:
        normalization = pd.read_csv(v1.RESULTS / "normalization.csv")
        minimum = float(normalization.iloc[0]["minimum"])
        maximum = float(normalization.iloc[0]["maximum"])

    if not np.isfinite([minimum, maximum]).all() or maximum <= minimum:
        raise ValueError("Invalid normalization bounds")

    print(f"\nNormalization bounds: {minimum:.3f}/{maximum:.3f}")
    pd.DataFrame([{"minimum": minimum, "maximum": maximum}]).to_csv(RESULTS / "normalization.csv", index=False)

    train = inspect_training_groups(train)

    train_dataset = MotherGroupDataset(train, frame_lookup, mask_lookup, minimum, maximum, augment=True)
    val_dataset = MotherGroupDataset(val, frame_lookup, mask_lookup, minimum, maximum, augment=False)
    test_dataset = MotherGroupDataset(test, frame_lookup, mask_lookup, minimum, maximum, augment=False)

    print(f"\nTraining mothers: {len(train_dataset):,}")
    print(f"Validation mothers: {len(val_dataset):,}")
    print(f"Test mothers: {len(test_dataset):,}")

    model = MotherCentricAssociationModel().to(DEVICE)
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    sanity_check(train_dataset, model)
    v1.FRAME_CACHE.clear()

    if args.sanity_only:
        print("\nSanity-only run complete.")
        return

    train_loader = make_loader(train_dataset, args.batch_size, True, args.num_workers)
    val_loader = make_loader(val_dataset, args.batch_size, False, args.num_workers)
    test_loader = make_loader(test_dataset, args.batch_size, False, args.num_workers)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    best_mrr = -np.inf
    best_epoch = 0
    epochs_without_improvement = 0
    history = []
    start_epoch = 1

    if args.resume:
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        best_mrr = checkpoint["best_mrr"]
        best_epoch = checkpoint["best_epoch"]
        epochs_without_improvement = checkpoint["epochs_without_improvement"]
        history = checkpoint["history"]
        start_epoch = checkpoint["epoch"] + 1

        print(f"\nResuming at epoch {start_epoch}")

    v1.print_metrics("SVM VALIDATION BASELINE", v1.ranking_metrics(val, "svm_rbf_score", EXPECTED_DIVISIONS["val"]))

    for epoch in range(start_epoch, args.epochs + 1):
        start = time.time()

        if DEVICE.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        train_start = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, epoch)
        train_seconds = time.time() - train_start

        val_start = time.time()
        val_predictions, val_loss = predict(model, val_loader, f"Epoch {epoch:02d} validation")
        val_seconds = time.time() - val_start

        metrics = v1.ranking_metrics(val_predictions, "cnn_gru_score", EXPECTED_DIVISIONS["val"])
        scheduler.step(metrics["mrr"])

        improved = metrics["mrr"] > best_mrr + 1e-5

        if improved:
            best_mrr = metrics["mrr"]
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        elapsed = time.time() - start
        lr = optimizer.param_groups[0]["lr"]
        peak_memory = torch.cuda.max_memory_allocated() / (1024 ** 3) if DEVICE.type == "cuda" else 0.0

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_top1": metrics["top1"],
            "val_top3": metrics["top3"],
            "val_top5": metrics["top5"],
            "val_top10": metrics["top10"],
            "val_mrr": metrics["mrr"],
            "learning_rate": lr,
            "train_seconds": train_seconds,
            "val_seconds": val_seconds,
            "elapsed_seconds": elapsed,
            "peak_gpu_memory_gib": peak_memory
        })

        state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "minimum": minimum,
            "maximum": maximum,
            "best_mrr": best_mrr,
            "best_epoch": best_epoch,
            "epochs_without_improvement": epochs_without_improvement,
            "history": history,
            "crop_size": CROP_SIZE,
            "context_frames": CONTEXT_FRAMES,
            "architecture": "mother_centric_cnn_gru_v2"
        }

        if improved:
            atomic_save(state, CHECKPOINT)

        atomic_save(state, LATEST_CHECKPOINT)
        pd.DataFrame(history).to_csv(RESULTS / "training_history.csv", index=False)
        plot_history(history)

        print(f"Epoch {epoch:02d} | train={train_loss:.4f} | val={val_loss:.4f} | top1={metrics['top1'] * 100:.2f}% | top3={metrics['top3'] * 100:.2f}% | top5={metrics['top5'] * 100:.2f}% | top10={metrics['top10'] * 100:.2f}% | MRR={metrics['mrr']:.4f} | lr={lr:.6f} | {elapsed / 60:.1f} min{' | BEST' if improved else ''}")
        print(f"Training: {train_seconds / 60:.2f} min | Validation: {val_seconds / 60:.2f} min | Peak GPU memory: {peak_memory:.2f} GiB")

        if epochs_without_improvement >= PATIENCE:
            print(f"\nEarly stopping at epoch {epoch}")
            break

    print(f"\nBest epoch: {best_epoch}")
    print(f"Best validation MRR: {best_mrr:.4f}")

    checkpoint = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    evaluate(model, val_loader, test_loader)

    print(f"\nBest model saved to {CHECKPOINT}")
    print(f"Results saved to {RESULTS}")


if __name__ == "__main__":
    main()