import argparse
import random
import time
from collections import OrderedDict
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
TEMPORAL = ROOT / "data/processed/temporal"

DRIVE = Path("/content/drive/MyDrive/cell-lineage-reconstruction")
if Path("/content").is_dir() and not DRIVE.is_dir():
    raise RuntimeError("Google Drive is not mounted or the project directory is missing.")

OUTPUT_ROOT = DRIVE if DRIVE.is_dir() else ROOT

MODELS = OUTPUT_ROOT / "models"
RESULTS = OUTPUT_ROOT / "results/temporal_cnn_gru"

MODELS.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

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
CACHE_SIZE = 128

KEYS = ["colony", "mother_id"]
PAIR_KEYS = KEYS + ["daughter_1_id", "daughter_2_id"]
ROLES = ["mother", "daughter_1", "daughter_2"]
VALID_MASK_STATUSES = {"ok", "touches_crop_edge", "centroid_outside_crop"}
EXPECTED_DIVISIONS = {"val": 166, "test": 154}

CHECKPOINT = MODELS / "temporal_cnn_gru.pt"
LATEST_CHECKPOINT = MODELS / "temporal_cnn_gru_latest.pt"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

FRAME_CACHE = OrderedDict()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_frame(path):
    if path in FRAME_CACHE:
        FRAME_CACHE.move_to_end(path)
        return FRAME_CACHE[path]

    with np.load(path, allow_pickle=False) as data:
        frame = {key: data[key] for key in ["fluorescence", "foreground", "masks", "label_ids", "valid"]}

    FRAME_CACHE[path] = frame

    if len(FRAME_CACHE) > CACHE_SIZE:
        FRAME_CACHE.popitem(last=False)

    return frame


def load_indexes():
    candidates = pd.read_csv(TEMPORAL / "temporal_candidates.csv")
    frames = pd.read_csv(TEMPORAL / "temporal_frame_index.csv")
    masks = pd.read_csv(TEMPORAL / "temporal_mask_index.csv")

    assert not candidates.duplicated(PAIR_KEYS).any()
    assert not frames.duplicated(KEYS + ["frame"]).any()
    assert not masks.duplicated(KEYS + ["track_id", "frame"]).any()
    assert candidates["crop_size"].eq(CROP_SIZE).all()

    print("\nCandidate counts:")
    print(pd.crosstab(candidates["split"], candidates["label"]))

    frame_lookup = {(r.colony, r.mother_id, r.frame): str(ROOT / r.cache_path) for r in frames.itertuples(index=False)}
    mask_lookup = {(r.colony, r.mother_id, r.track_id, r.frame): (int(r.label_id), r.status) for r in masks.itertuples(index=False)}

    missing = [path for path in frame_lookup.values() if not Path(path).exists()]

    if missing:
        raise FileNotFoundError(f"{len(missing)} cache files missing. Example: {missing[0]}")

    return candidates, frame_lookup, mask_lookup


def prepare_sequences(candidates, frame_lookup):
    candidates = candidates.copy()

    candidates["latest_daughter_frame"] = candidates[["daughter_1_frame", "daughter_2_frame"]].max(axis=1)
    latest = candidates.groupby(KEYS)["latest_daughter_frame"].transform("max")

    candidates["sequence_start"] = (candidates["mother_frame"] - CONTEXT_FRAMES).clip(lower=0)
    candidates["sequence_end"] = np.minimum(latest + CONTEXT_FRAMES, candidates["last_frame"])
    candidates["training_sequence_length"] = candidates["sequence_end"] - candidates["sequence_start"] + 1

    for row in candidates.drop_duplicates(KEYS).itertuples(index=False):
        for frame in range(row.sequence_start, row.sequence_end + 1):
            key = (row.colony, row.mother_id, frame)

            if key not in frame_lookup:
                raise KeyError(f"Missing temporal frame: {key}")

    print("\nSequence lengths:")
    print(candidates.groupby("split")["training_sequence_length"].describe().round(2))

    return candidates


def attach_coverage(candidates, mask_lookup):
    candidates = candidates.copy()

    for role in ROLES:
        statuses = []

        for row in candidates.itertuples(index=False):
            track_id = getattr(row, f"{role}_id")
            frame = getattr(row, f"{role}_frame")
            key = (row.colony, row.mother_id, track_id, frame)
            statuses.append(mask_lookup.get(key, (-1, "missing_observation"))[1])

        candidates[f"{role}_status"] = statuses

    statuses = candidates[[f"{role}_status" for role in ROLES]]
    outside = statuses.eq("centroid_outside_crop").any(axis=1)
    partial = statuses.eq("touches_crop_edge").any(axis=1)
    other = ~statuses.isin(VALID_MASK_STATUSES).all(axis=1)

    candidates["coverage"] = np.select([outside, other, partial], ["outside_crop", "other_qc_issue", "partially_visible"], default="fully_visible")

    print("\nEndpoint coverage:")
    print(pd.crosstab([candidates["split"], candidates["label"]], candidates["coverage"]))

    return candidates


def compute_normalization(train, frame_lookup):
    paths = set()

    for row in train.drop_duplicates(KEYS).itertuples(index=False):
        for frame in range(row.sequence_start, row.sequence_end + 1):
            paths.add(frame_lookup[(row.colony, row.mother_id, frame)])

    rng = np.random.default_rng(SEED)
    pixels = []

    for path in tqdm(sorted(paths), desc="Training normalization"):
        with np.load(path) as data:
            values = data["fluorescence"][data["valid"]]
            if len(values) > 0:
                pixels.append(rng.choice(values, size=min(1024, len(values)), replace=False))

    pixels = np.concatenate(pixels).astype(np.float32)

    lower_fit, upper_fit = np.percentile(pixels, [1, 99])
    central_pixels = pixels[(pixels >= lower_fit) & (pixels <= upper_fit)]

    mean = float(central_pixels.mean())
    std = float(central_pixels.std())

    lower = max(0.0, mean - 2 * std)
    upper = mean + 6 * std

    print(f"\nUnique training frames: {len(paths):,}")
    print(f"Sampled training pixels: {len(pixels):,}")
    print(f"Robust Gaussian mean/std: {mean:.3f}/{std:.3f}")
    print(f"Auto-contrast bounds: {lower:.3f}/{upper:.3f}")
    print(f"Lower clipped pixels: {100 * np.mean(pixels < lower):.3f}%")
    print(f"Upper clipped pixels: {100 * np.mean(pixels > upper):.3f}%")

    FRAME_CACHE.clear()

    return lower, upper


class TemporalAssociationDataset(Dataset):
    def __init__(self, candidates, frame_lookup, mask_lookup, minimum, maximum, augment=False):
        self.candidates = candidates.reset_index(drop=True)
        self.records = list(self.candidates.itertuples(index=False))
        self.frame_lookup = frame_lookup
        self.mask_lookup = mask_lookup
        self.minimum = minimum
        self.maximum = maximum
        self.augment = augment

    def __len__(self):
        return len(self.records)

    def target_mask(self, data, row, track_id, frame):
        key = (row.colony, row.mother_id, track_id, frame)
        observation = self.mask_lookup.get(key)
        empty = np.zeros((CROP_SIZE, CROP_SIZE), dtype=bool)

        if observation is None:
            return empty

        label_id, status = observation

        if status not in VALID_MASK_STATUSES:
            return empty

        indices = np.flatnonzero(data["label_ids"] == label_id)

        if len(indices) != 1:
            return empty

        return data["masks"][indices[0]].astype(bool) & data["valid"].astype(bool)

    def __getitem__(self, index):
        row = self.records[index]
        sequence = []

        for frame in range(row.sequence_start, row.sequence_end + 1):
            path = self.frame_lookup[(row.colony, row.mother_id, frame)]
            data = load_frame(path)
            valid = data["valid"].astype(bool)

            fluorescence = data["fluorescence"].astype(np.float32)
            fluorescence = (fluorescence - self.minimum) / (self.maximum - self.minimum)
            fluorescence = np.clip(fluorescence, 0.0, 1.0)
            fluorescence[~valid] = 0.0

            foreground = data["foreground"].astype(bool) & valid
            mother = np.zeros((CROP_SIZE, CROP_SIZE), dtype=bool)
            daughters = np.zeros((CROP_SIZE, CROP_SIZE), dtype=bool)

            if row.mother_frame - CONTEXT_FRAMES <= frame <= row.mother_frame:
                mother = self.target_mask(data, row, row.mother_id, frame)

            if row.daughter_1_frame <= frame <= row.daughter_1_frame + CONTEXT_FRAMES:
                daughters |= self.target_mask(data, row, row.daughter_1_id, frame)

            if row.daughter_2_frame <= frame <= row.daughter_2_frame + CONTEXT_FRAMES:
                daughters |= self.target_mask(data, row, row.daughter_2_id, frame)

            channels = np.stack([fluorescence, foreground, mother, daughters], axis=0).astype(np.float32)
            sequence.append(channels)

        sequence = np.stack(sequence, axis=0)

        if self.augment:
            sequence = np.rot90(sequence, random.randint(0, 3), axes=(-2, -1))

            if random.random() < 0.5:
                sequence = np.flip(sequence, axis=-1)

            if random.random() < 0.5:
                sequence = np.flip(sequence, axis=-2)

        sequence = torch.from_numpy(np.ascontiguousarray(sequence))
        label = torch.tensor(row.label, dtype=torch.float32)

        return sequence, label, index


def collate_sequences(batch):
    sequences, labels, indices = zip(*batch)
    lengths = torch.tensor([sequence.shape[0] for sequence in sequences], dtype=torch.long)
    sequences = pad_sequence(sequences, batch_first=True, padding_value=0.0)

    return sequences, torch.stack(labels), lengths, torch.tensor(indices)


def make_loader(dataset, batch_size, shuffle, num_workers):
    kwargs = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "collate_fn": collate_sequences,
        "pin_memory": DEVICE.type == "cuda"
    }

    if num_workers > 0:
        kwargs.update({"persistent_workers": True, "prefetch_factor": 1})

    return DataLoader(**kwargs)


class FrameEncoder(nn.Module):
    def __init__(self, embedding_dim=EMBEDDING_DIM):
        super().__init__()

        layers = []
        in_channels = 4

        for out_channels in [16, 32, 64, 128]:
            layers.extend([
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2)
            ])

            in_channels = out_channels

        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.projection = nn.Sequential(nn.Flatten(), nn.Linear(128 * 4 * 4, embedding_dim), nn.ReLU(inplace=True))

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)

        return self.projection(x)


class TemporalAssociationModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = FrameEncoder()
        self.gru = nn.GRU(input_size=EMBEDDING_DIM, hidden_size=HIDDEN_DIM, num_layers=1, batch_first=True)
        self.classifier = nn.Sequential(nn.Linear(HIDDEN_DIM, 64), nn.ReLU(inplace=True), nn.Dropout(0.3), nn.Linear(64, 1))

    def forward(self, x, lengths):
        batch_size, timepoints, channels, height, width = x.shape

        valid = torch.arange(timepoints, device=x.device)[None, :] < lengths.to(x.device)[:, None]
        embeddings = self.encoder(x[valid])

        sequence_embeddings = embeddings.new_zeros(batch_size, timepoints, EMBEDDING_DIM)
        sequence_embeddings[valid] = embeddings

        packed = pack_padded_sequence(sequence_embeddings, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, hidden = self.gru(packed)

        return self.classifier(hidden[-1]).squeeze(-1)


def sanity_check(dataset, model):
    sequence, label, index = dataset[0]

    print("\nDATASET SANITY CHECK")
    print(f"Input shape: {tuple(sequence.shape)}")
    print(f"Label: {label.item()}")
    print(f"Data type: {sequence.dtype}")

    assert sequence.ndim == 4
    assert sequence.shape[1:] == (4, CROP_SIZE, CROP_SIZE)
    assert torch.isfinite(sequence).all()
    assert sequence.min() >= 0
    assert sequence.max() <= 1

    for channel, name in enumerate(["Fluorescence", "Foreground", "Mother", "Daughters"]):
        values = sequence[:, channel]
        print(f"{name}: min={values.min():.3f}, max={values.max():.3f}, nonzero={torch.count_nonzero(values).item():,}")

    model.eval()

    with torch.no_grad():
        logits = model(sequence.unsqueeze(0).to(DEVICE), torch.tensor([len(sequence)]))

    assert logits.shape == (1,)
    assert torch.isfinite(logits).all()

    print(f"Forward-pass logit: {logits.item():.4f}")
    print("Sanity check passed.")


def train_epoch(model, loader, optimizer, criterion, epoch):
    model.train()

    total_loss, total_samples = 0.0, 0
    progress = tqdm(loader, desc=f"Epoch {epoch:02d} train", leave=False)

    for sequences, labels, lengths, _ in progress:
        sequences = sequences.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        logits = model(sequences, lengths)
        loss = criterion(logits, labels)

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss")

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        total_loss += loss.item() * len(labels)
        total_samples += len(labels)

        progress.set_postfix(loss=f"{total_loss / total_samples:.4f}")

    return total_loss / total_samples


def predict(model, loader, criterion, description):
    model.eval()

    predictions = np.full(len(loader.dataset), np.nan, dtype=np.float32)
    total_loss, total_known = 0.0, 0

    with torch.no_grad():
        for sequences, labels, lengths, indices in tqdm(loader, desc=description, leave=False):
            sequences = sequences.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            logits = model(sequences, lengths)
            predictions[indices.numpy()] = torch.sigmoid(logits).cpu().numpy()

            known = labels >= 0

            if known.any():
                loss = criterion(logits[known], labels[known])
                total_loss += loss.item() * known.sum().item()
                total_known += known.sum().item()

    if not np.isfinite(predictions).all():
        raise RuntimeError("Missing or non-finite predictions")

    result = loader.dataset.candidates.copy()
    result["cnn_gru_score"] = predictions

    return result, total_loss / max(total_known, 1)


def rank_candidates(data, score_column):
    ranked = data.sort_values(KEYS + [score_column, "daughter_1_id", "daughter_2_id"], ascending=[True, True, False, True, True]).copy()
    ranked["rank"] = ranked.groupby(KEYS).cumcount() + 1

    return ranked


def ranking_metrics(data, score_column, expected_divisions=None):
    ranked = rank_candidates(data, score_column)
    positives = ranked[ranked["label"] == 1]
    ranks = positives.groupby(KEYS)["rank"].min().to_numpy()

    found = len(ranks)
    total = found if expected_divisions is None else expected_divisions

    if total < found:
        raise ValueError(f"Found {found} positive mothers, expected at most {total}")

    denominator = max(total, 1)

    return {
        "divisions": total,
        "candidate_recall": found / denominator,
        "top1": float(np.sum(ranks <= 1) / denominator),
        "top3": float(np.sum(ranks <= 3) / denominator),
        "top5": float(np.sum(ranks <= 5) / denominator),
        "top10": float(np.sum(ranks <= 10) / denominator),
        "mrr": float(np.sum(1.0 / ranks) / denominator),
        "conditional_top1": float(np.mean(ranks <= 1)) if found else 0.0
    }


def print_metrics(name, metrics):
    print(f"\n{name}")
    print(f"Divisions: {metrics['divisions']}")
    print(f"Candidate recall: {metrics['candidate_recall'] * 100:.2f}%")

    for k in [1, 3, 5, 10]:
        print(f"Top-{k}: {metrics[f'top{k}'] * 100:.2f}%")

    print(f"MRR: {metrics['mrr']:.4f}")
    print(f"Conditional top-1: {metrics['conditional_top1'] * 100:.2f}%")


def evaluate_coverage(data, score_column):
    ranked = rank_candidates(data, score_column)
    positives = ranked[ranked["label"] == 1].sort_values("rank").drop_duplicates(KEYS)

    rows = []

    for coverage, group in positives.groupby("coverage"):
        ranks = group["rank"].to_numpy()

        rows.append({
            "model": score_column,
            "coverage": coverage,
            "divisions": len(group),
            "top1": np.mean(ranks <= 1),
            "top3": np.mean(ranks <= 3),
            "top5": np.mean(ranks <= 5),
            "mrr": np.mean(1.0 / ranks)
        })

    return pd.DataFrame(rows)


def fully_visible_comparison(data):
    visible = data[data["coverage"] == "fully_visible"].copy()
    eligible = visible.loc[visible["label"] == 1, KEYS].drop_duplicates()
    visible = visible.merge(eligible, on=KEYS, how="inner")

    rows = []

    for score in ["svm_rbf_score", "cnn_gru_score"]:
        metrics = ranking_metrics(visible, score)
        rows.append({"model": score, "subset": "fully_visible_candidates", "candidates": len(visible), **metrics})

    return pd.DataFrame(rows)


def plot_history(history):
    history = pd.DataFrame(history)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history["epoch"], history["train_loss"], label="Training")
    ax.plot(history["epoch"], history["val_loss"], label="Validation")
    ax.set(xlabel="Epoch", ylabel="Weighted BCE loss", title="Temporal CNN + GRU training loss")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(RESULTS / "loss.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))

    for metric, label in [("val_top1", "Top-1"), ("val_top3", "Top-3"), ("val_top5", "Top-5"), ("val_mrr", "MRR")]:
        ax.plot(history["epoch"], history[metric], label=label)

    ax.set(xlabel="Epoch", ylabel="Ranking performance", title="Validation ranking performance", ylim=(0, 1.02))
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(RESULTS / "ranking.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--sanity-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    set_seed(SEED)

    print("=" * 70)
    print("TEMPORAL CNN + GRU ASSOCIATION TRAINING")
    print("=" * 70)
    print(f"Device: {DEVICE}")
    print(f"Crop size: {CROP_SIZE}")
    print(f"Context frames: {CONTEXT_FRAMES}")
    print(f"Batch size: {args.batch_size}")
    print(f"DataLoader workers: {args.num_workers}")
    print("Mixed precision: Disabled")
    print(f"Checkpoint directory: {MODELS}")
    print(f"Results directory: {RESULTS}")

    if DEVICE.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    candidates, frame_lookup, mask_lookup = load_indexes()
    candidates = prepare_sequences(candidates, frame_lookup)
    candidates = attach_coverage(candidates, mask_lookup)

    train = candidates[(candidates["split"] == "train") & candidates["label"].isin([0, 1])].copy()
    val = candidates[candidates["split"] == "val"].copy()
    test = candidates[candidates["split"] == "test"].copy()

    positives = int(train["label"].eq(1).sum())
    negatives = int(train["label"].eq(0).sum())

    assert positives == 765
    assert negatives == 6459
    assert len(val) == 22949
    assert len(test) == 21122

    positive_weight = negatives / positives

    print(f"\nTraining positives: {positives:,}")
    print(f"Training negatives: {negatives:,}")
    print(f"Validation candidates: {len(val):,}")
    print(f"Test candidates: {len(test):,}")
    print(f"Positive class weight: {positive_weight:.4f}")

    normalization_path = RESULTS / "normalization.csv"

    if args.resume:
        checkpoint = torch.load(LATEST_CHECKPOINT, map_location=DEVICE, weights_only=False)
        minimum, maximum = checkpoint["minimum"], checkpoint["maximum"]
    else:
        minimum, maximum = compute_normalization(train, frame_lookup)

    pd.DataFrame([{"minimum": minimum, "maximum": maximum}]).to_csv(normalization_path, index=False)

    train_dataset = TemporalAssociationDataset(train, frame_lookup, mask_lookup, minimum, maximum, augment=True)
    val_dataset = TemporalAssociationDataset(val, frame_lookup, mask_lookup, minimum, maximum, augment=False)
    test_dataset = TemporalAssociationDataset(test, frame_lookup, mask_lookup, minimum, maximum, augment=False)

    model = TemporalAssociationModel().to(DEVICE)
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"\nTrainable parameters: {parameters:,}")

    sanity_check(train_dataset, model)

    if args.sanity_only:
        print("\nSanity-only run complete.")
        return

    FRAME_CACHE.clear()

    train_loader = make_loader(train_dataset, args.batch_size, True, args.num_workers)
    val_loader = make_loader(val_dataset, args.batch_size, False, args.num_workers)
    test_loader = make_loader(test_dataset, args.batch_size, False, args.num_workers)

    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(positive_weight, device=DEVICE))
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

    print_metrics("SVM VALIDATION BASELINE", ranking_metrics(val, "svm_rbf_score", EXPECTED_DIVISIONS["val"]))

    for epoch in range(start_epoch, args.epochs + 1):
        start = time.time()

        train_loss = train_epoch(model, train_loader, optimizer, criterion, epoch)
        val_predictions, val_loss = predict(model, val_loader, criterion, f"Epoch {epoch:02d} validation")
        metrics = ranking_metrics(val_predictions, "cnn_gru_score", EXPECTED_DIVISIONS["val"])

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
            "elapsed_seconds": elapsed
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
            "context_frames": CONTEXT_FRAMES
        }

        torch.save(state, LATEST_CHECKPOINT)

        if improved:
            torch.save(state, CHECKPOINT)

        pd.DataFrame(history).to_csv(RESULTS / "training_history.csv", index=False)
        plot_history(history)

        print(f"Epoch {epoch:02d} | train={train_loss:.4f} | val={val_loss:.4f} | top1={metrics['top1'] * 100:.2f}% | top3={metrics['top3'] * 100:.2f}% | top5={metrics['top5'] * 100:.2f}% | MRR={metrics['mrr']:.4f} | lr={lr:.6f} | {elapsed / 60:.1f} min{' | BEST' if improved else ''}")

        if epochs_without_improvement >= PATIENCE:
            print(f"\nEarly stopping at epoch {epoch}")
            break

    print(f"\nBest epoch: {best_epoch}")
    print(f"Best validation MRR: {best_mrr:.4f}")

    checkpoint = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    comparison = []
    coverage_results = []
    visible_results = []

    for split, loader in [("val", val_loader), ("test", test_loader)]:
        predictions, loss = predict(model, loader, criterion, f"Final {split} evaluation")
        predictions.to_csv(RESULTS / f"{split}_predictions.csv", index=False)

        for score in ["svm_rbf_score", "cnn_gru_score"]:
            metrics = ranking_metrics(predictions, score, EXPECTED_DIVISIONS[split])
            print_metrics(f"{split.upper()} | {score}", metrics)

            comparison.append({"split": split, "model": score, **metrics})

            coverage = evaluate_coverage(predictions, score)
            coverage["split"] = split
            coverage_results.append(coverage)

        visible = fully_visible_comparison(predictions)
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

    print(f"\nBest model saved to {CHECKPOINT}")
    print(f"Results saved to {RESULTS}")


if __name__ == "__main__":
    main()