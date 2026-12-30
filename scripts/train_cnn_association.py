from pathlib import Path
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures/cnn"

SEED = 42
CROP_SIZE = 96
EMBEDDING_DIM = 128
BATCH_SIZE = 64
INFERENCE_BATCH_SIZE = 128

EPOCHS = 50
PATIENCE = 7
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001

LR_FACTOR = 0.5
LR_PATIENCE = 3
MIN_LR = 1e-6

AUGMENTATION = True
TOP_K = [1, 3, 5, 10]

MOTHER_KEYS = ["colony", "mother_id"]
PAIR_KEYS = ["colony", "mother_id", "daughter_1_id", "daughter_2_id"]
IMAGE_COLUMNS = ["mother_image", "daughter_1_image", "daughter_2_image"]


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def sort_daughters(data):
    d1 = data["daughter_1_id"].copy()
    d2 = data["daughter_2_id"].copy()

    data["daughter_1_id"] = np.minimum(d1, d2)
    data["daughter_2_id"] = np.maximum(d1, d2)

    return data


def load_data():
    pairs = pd.read_csv(PROCESSED / "scored_daughter_pairs.csv")
    tracks = pd.read_csv(PROCESSED / "tracks.csv")
    divisions = pd.read_csv(PROCESSED / "divisions.csv")
    image_index = pd.read_csv(PROCESSED / "image_index.csv")

    pairs = sort_daughters(pairs)

    truth = divisions[["colony", "mother_original", "daughter_1_original", "daughter_2_original", "split"]].copy()

    truth = truth.rename(columns={
        "mother_original": "mother_id",
        "daughter_1_original": "daughter_1_id",
        "daughter_2_original": "daughter_2_id"
    })

    truth = sort_daughters(truth)

    if pairs.duplicated(PAIR_KEYS).any():
        raise ValueError("Duplicate candidate pairs.")

    if truth.duplicated(MOTHER_KEYS).any():
        raise ValueError("Duplicate ground-truth mothers.")

    print(f"Candidate pairs: {len(pairs):,}")
    print(f"Annotated divisions: {len(truth):,}")
    print(f"Indexed images: {len(image_index):,}")

    return pairs, tracks, truth, image_index


def build_training_data(pairs, tracks, truth):
    mother_splits = truth[MOTHER_KEYS + ["split"]].rename(columns={"split": "truth_split"})

    data = pairs.merge(mother_splits, on=MOTHER_KEYS, how="left", validate="many_to_one")

    positive_keys = pd.MultiIndex.from_frame(truth[PAIR_KEYS])
    candidate_keys = pd.MultiIndex.from_frame(data[PAIR_KEYS])

    data["is_positive"] = candidate_keys.isin(positive_keys)

    track_splits = tracks.set_index(["colony", "original_id"])["split"]

    for role in ["mother", "daughter_1", "daughter_2"]:
        keys = pd.MultiIndex.from_arrays([data["colony"], data[f"{role}_id"]])
        data[f"{role}_split"] = track_splits.reindex(keys).to_numpy()

    eligible = (
        (data["truth_split"] == "train") &
        (data["mother_split"] == "train") &
        (data["daughter_1_split"] == "train") &
        (data["daughter_2_split"] == "train")
    )

    train = data.loc[eligible].copy()
    train["label"] = train["is_positive"].astype(int)

    positives = int(train["label"].sum())
    negatives = len(train) - positives

    print("\nSUPERVISED TRAINING DATA")
    print(f"Positive pairs: {positives:,}")
    print(f"Negative pairs: {negatives:,}")
    print(f"Total training pairs: {len(train):,}")

    if positives != 765 or negatives != 6459:
        raise ValueError("Training labels differ from the classical baseline. Check train_association.py.")

    return train


def load_images(image_index):
    image_index = image_index.reset_index(drop=True).copy()
    image_index["image_id"] = np.arange(len(image_index))

    images = np.empty((len(image_index), CROP_SIZE, CROP_SIZE), dtype=np.uint16)

    for i, row in enumerate(tqdm(image_index.itertuples(index=False), total=len(image_index), desc="Loading cached images")):
        image = np.load(ROOT / row.image_path)

        if image.shape != (CROP_SIZE, CROP_SIZE):
            raise ValueError(f"Invalid image shape: {row.image_path}")

        images[i] = image

    lookup = image_index.set_index(["colony", "original_id", "role"])["image_id"]

    if not lookup.index.is_unique:
        raise ValueError("Duplicate image index entries.")

    print(f"Image array: {images.shape}")
    print(f"Image memory: {images.nbytes / 1e6:.2f} MB")

    return images, lookup, image_index


def attach_image_ids(data, lookup):
    data = data.copy()

    for role in ["mother", "daughter_1", "daughter_2"]:
        image_role = "mother" if role == "mother" else "daughter"

        keys = pd.MultiIndex.from_arrays([data["colony"], data[f"{role}_id"], np.repeat(image_role, len(data))])

        indices = lookup.reindex(keys)

        if indices.isna().any():
            raise ValueError(f"Missing images for {role}.")

        data[f"{role}_image"] = indices.to_numpy(dtype=np.int64)

    return data


def fit_normalization(images, train):
    indices = np.unique(train[IMAGE_COLUMNS].to_numpy().ravel())

    minimum = min(float(images[i].min()) for i in indices)
    maximum = max(float(images[i].max()) for i in indices)

    if maximum <= minimum:
        raise ValueError("Invalid normalization bounds.")

    print("\nNORMALIZATION")
    print(f"Unique training images: {len(indices):,}")
    print(f"Training minimum: {minimum}")
    print(f"Training maximum: {maximum}")

    return minimum, maximum


def normalize_images(images, indices, minimum, maximum, device):
    batch = images[indices].astype(np.float32)
    batch = (batch - minimum) / (maximum - minimum)
    batch = np.clip(batch, 0.0, 1.0)

    return torch.from_numpy(batch).unsqueeze(1).to(device)


def augment_triplet(triplet):
    rotations = np.random.randint(0, 4)
    horizontal_flip = np.random.rand() < 0.5
    vertical_flip = np.random.rand() < 0.5

    triplet = np.rot90(triplet, k=rotations, axes=(-2, -1))

    if horizontal_flip:
        triplet = np.flip(triplet, axis=-1)

    if vertical_flip:
        triplet = np.flip(triplet, axis=-2)

    return np.ascontiguousarray(triplet)


def prepare_training_batch(images, indices, minimum, maximum, device):
    batch = images[indices].astype(np.float32)

    if AUGMENTATION:
        for i in range(len(batch)):
            batch[i] = augment_triplet(batch[i])

    batch = (batch - minimum) / (maximum - minimum)
    batch = np.clip(batch, 0.0, 1.0)

    batch = torch.from_numpy(batch).unsqueeze(2).to(device)

    mother, daughter_1, daughter_2 = batch.unbind(dim=1)

    return mother, daughter_1, daughter_2


def convolutional_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2)
    )


class CNNEncoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            convolutional_block(1, 16),
            convolutional_block(16, 32),
            convolutional_block(32, 64),
            convolutional_block(64, 128),
            nn.AdaptiveAvgPool2d((3, 3))
        )

        self.embedding = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 3 * 3, EMBEDDING_DIM),
            nn.ReLU()
        )

    def forward(self, x):
        return self.embedding(self.features(x))


class AssociationCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = CNNEncoder()

        self.classifier = nn.Sequential(
            nn.Linear(EMBEDDING_DIM * 3, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )

    def classify_embeddings(self, mother, daughter_1, daughter_2):
        daughter_mean = (daughter_1 + daughter_2) / 2
        daughter_difference = torch.abs(daughter_1 - daughter_2)

        features = torch.cat([mother, daughter_mean, daughter_difference], dim=1)

        return self.classifier(features).squeeze(1)

    def forward(self, mother, daughter_1, daughter_2):
        images = torch.cat([mother, daughter_1, daughter_2], dim=0)

        embeddings = self.encoder(images)
        mother, daughter_1, daughter_2 = embeddings.chunk(3, dim=0)

        return self.classify_embeddings(mother, daughter_1, daughter_2)


def make_train_loader(train):
    indices = torch.tensor(train[IMAGE_COLUMNS].to_numpy(), dtype=torch.long)
    labels = torch.tensor(train["label"].to_numpy(), dtype=torch.float32)

    dataset = TensorDataset(indices, labels)
    generator = torch.Generator().manual_seed(SEED)

    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, generator=generator)


def train_epoch(model, loader, images, minimum, maximum, optimizer, criterion, device, epoch):
    model.train()

    total_loss = 0.0
    total_samples = 0

    progress = tqdm(loader, desc=f"Epoch {epoch:02d} training", dynamic_ncols=True)

    for indices, labels in progress:
        indices = indices.numpy()
        labels = labels.to(device)

        mother, daughter_1, daughter_2 = prepare_training_batch(images, indices, minimum, maximum, device)

        optimizer.zero_grad()

        logits = model(mother, daughter_1, daughter_2)
        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(labels)
        total_samples += len(labels)

        progress.set_postfix(loss=f"{total_loss / total_samples:.4f}")

    return total_loss / total_samples


@torch.inference_mode()
def encode_images(model, images, indices, minimum, maximum, device):
    model.eval()

    indices = np.unique(indices)
    embeddings = torch.zeros((len(images), EMBEDDING_DIM), dtype=torch.float32)

    for start in tqdm(range(0, len(indices), INFERENCE_BATCH_SIZE), desc="Encoding unique images", leave=False):
        batch_indices = indices[start:start + INFERENCE_BATCH_SIZE]
        batch = normalize_images(images, batch_indices, minimum, maximum, device)

        output = model.encoder(batch).cpu()
        embeddings[batch_indices] = output

    return embeddings


@torch.inference_mode()
def score_candidates(model, data, embeddings, device):
    model.eval()

    indices = data[IMAGE_COLUMNS].to_numpy()
    scores = []

    for start in range(0, len(indices), 4096):
        batch = indices[start:start + 4096]

        mother = embeddings[batch[:, 0]].to(device)
        daughter_1 = embeddings[batch[:, 1]].to(device)
        daughter_2 = embeddings[batch[:, 2]].to(device)

        logits = model.classify_embeddings(mother, daughter_1, daughter_2)
        scores.append(logits.cpu().numpy())

    return np.concatenate(scores) if scores else np.empty(0)


def get_split_candidates(pairs, truth, split):
    division_keys = truth.loc[truth["split"] == split, MOTHER_KEYS]

    return pairs.merge(division_keys, on=MOTHER_KEYS, how="inner", validate="many_to_one")


def evaluate(candidates, truth, split, score_column):
    ground_truth = truth[truth["split"] == split].copy()

    ranked = candidates.sort_values(
        MOTHER_KEYS + [score_column, "daughter_1_id", "daughter_2_id"],
        ascending=[True, True, False, True, True]
    ).copy()

    ranked["rank"] = ranked.groupby(MOTHER_KEYS).cumcount() + 1

    details = ground_truth.merge(ranked[PAIR_KEYS + ["rank"]], on=PAIR_KEYS, how="left", validate="one_to_one")

    n_total = len(details)
    n_found = int(details["rank"].notna().sum())

    metrics = {
        "candidate_recall": n_found / n_total,
        "mrr": float((1 / details["rank"]).fillna(0).mean())
    }

    for k in TOP_K:
        correct = int(details["rank"].le(k).sum())

        metrics[f"top_{k}"] = correct / n_total
        metrics[f"conditional_top_{k}"] = correct / n_found if n_found else 0

    return metrics, details


def print_metrics(name, metrics, details):
    total = len(details)
    found = int(details["rank"].notna().sum())

    print(f"\n{name.upper()}")
    print(f"Candidate recall: {found}/{total} ({metrics['candidate_recall']:.2%})")

    for k in TOP_K:
        correct = int(details["rank"].le(k).sum())
        print(f"Top-{k}: {correct}/{total} ({metrics[f'top_{k}']:.2%}) | Conditional: {metrics[f'conditional_top_{k}']:.2%}")

    print(f"Mean reciprocal rank: {metrics['mrr']:.4f}")

    print("\nTop-1 by colony:")

    for colony, group in details.groupby("colony"):
        correct = int(group["rank"].eq(1).sum())
        print(f"  {colony}: {correct}/{len(group)} ({correct / len(group):.2%})")


def plot_training_history(history, best_epoch):
    history = pd.DataFrame(history)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    axes[0, 0].plot(history["epoch"], history["train_loss"], marker="o", markersize=3)
    axes[0, 0].set_title("Training loss")
    axes[0, 0].set_ylabel("Weighted BCE loss")

    for k in TOP_K:
        axes[0, 1].plot(history["epoch"], history[f"val_top_{k}"] * 100, label=f"Top-{k}")

    axes[0, 1].set_title("Validation association accuracy")
    axes[0, 1].set_ylabel("Accuracy (%)")
    axes[0, 1].set_ylim(0, 105)
    axes[0, 1].legend()

    axes[1, 0].plot(history["epoch"], history["val_mrr"], marker="o", markersize=3, color="tab:green")
    axes[1, 0].set_title("Validation mean reciprocal rank")
    axes[1, 0].set_ylabel("MRR")
    axes[1, 0].set_ylim(0, 1.05)

    axes[1, 1].step(history["epoch"], history["learning_rate"], where="post", color="tab:purple")
    axes[1, 1].set_title("Learning rate")
    axes[1, 1].set_ylabel("Learning rate")
    axes[1, 1].set_yscale("log")

    for ax in axes.ravel():
        ax.set_xlabel("Epoch")
        ax.axvline(best_epoch, color="gray", linestyle="--", alpha=0.6)
        ax.grid(alpha=0.25)

    fig.suptitle(f"CNN training history — Best checkpoint: epoch {best_epoch}")
    fig.tight_layout()
    fig.savefig(FIGURES / "training_history.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    history.to_csv(RESULTS / "cnn_training_history.csv", index=False)


def plot_model_comparison(comparison):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

    for ax, split in zip(axes, ["val", "test"]):
        subset = comparison[comparison["split"] == split]
        x = np.arange(len(TOP_K))

        for i, (_, row) in enumerate(subset.iterrows()):
            values = [row[f"top_{k}"] * 100 for k in TOP_K]
            bars = ax.bar(x + (i - 0.5) * 0.35, values, width=0.35, label=row["model"])

            ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=3)

        ax.set_xticks(x, [f"Top-{k}" for k in TOP_K])
        ax.set_title("Validation" if split == "val" else "Held-out test")
        ax.set_ylim(0, 110)
        ax.set_ylabel("Association accuracy (%)")
        ax.legend()
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Image-based CNN vs. handcrafted-feature SVM")
    fig.tight_layout()
    fig.savefig(FIGURES / "cnn_vs_svm.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    set_seed()

    MODELS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    device = get_device()

    print("=" * 65)
    print("LAMIN B1 CNN ASSOCIATION")
    print("=" * 65)
    print(f"Device: {device}")
    print(f"Maximum epochs: {EPOCHS}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Initial learning rate: {LEARNING_RATE}")
    print(f"Weight decay: {WEIGHT_DECAY}")
    print(f"LR reduction factor: {LR_FACTOR}")
    print(f"LR scheduler patience: {LR_PATIENCE}")
    print(f"Early stopping patience: {PATIENCE}")
    print(f"Synchronized augmentation: {AUGMENTATION}")

    pairs, tracks, truth, image_index = load_data()

    train = build_training_data(pairs, tracks, truth)

    images, lookup, image_index = load_images(image_index)

    train = attach_image_ids(train, lookup)
    pairs = attach_image_ids(pairs, lookup)

    val_candidates = get_split_candidates(pairs, truth, "val")

    print(f"\nValidation candidate pairs: {len(val_candidates):,}")

    minimum, maximum = fit_normalization(images, train)

    train_loader = make_train_loader(train)

    model = AssociationCNN().to(device)

    n_positive = int(train["label"].sum())
    n_negative = len(train) - n_positive

    pos_weight = torch.tensor(n_negative / n_positive, dtype=torch.float32, device=device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=LR_FACTOR,
        patience=LR_PATIENCE, min_lr=MIN_LR
    )

    print("\nMODEL")
    print(model)
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"Positive class weight: {pos_weight.item():.4f}")

    val_indices = val_candidates[IMAGE_COLUMNS].to_numpy().ravel()

    checkpoint_path = MODELS / "cnn_association.pt"

    history = []
    best_score = (-1.0, -1.0)
    best_epoch = 0
    epochs_without_improvement = 0

    for epoch in range(1, EPOCHS + 1):
        current_lr = optimizer.param_groups[0]["lr"]

        train_loss = train_epoch(
            model, train_loader, images, minimum, maximum,
            optimizer, criterion, device, epoch
        )

        embeddings = encode_images(model, images, val_indices, minimum, maximum, device)

        val_candidates["cnn_score"] = score_candidates(model, val_candidates, embeddings, device)

        metrics, _ = evaluate(val_candidates, truth, "val", "cnn_score")

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "learning_rate": current_lr,
            **{f"val_{key}": value for key, value in metrics.items()}
        })

        print(f"\nEpoch {epoch}/{EPOCHS}")
        print(f"Training loss: {train_loss:.4f}")
        print(f"Learning rate: {current_lr:.8f}")
        print(" | ".join(f"Top-{k}: {metrics[f'top_{k}']:.2%}" for k in TOP_K))
        print(f"Validation MRR: {metrics['mrr']:.4f}")

        scheduler.step(metrics["mrr"])

        next_lr = optimizer.param_groups[0]["lr"]

        if next_lr < current_lr:
            print(f"Learning rate reduced: {current_lr:.8f} -> {next_lr:.8f}")

        selection_score = (metrics["top_1"], metrics["mrr"])

        if selection_score > best_score:
            best_score = selection_score
            best_epoch = epoch
            epochs_without_improvement = 0

            torch.save({
                "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "epoch": epoch,
                "validation_metrics": {k: float(v) for k, v in metrics.items()},
                "normalization_min": minimum,
                "normalization_max": maximum,
                "crop_size": CROP_SIZE,
                "embedding_dim": EMBEDDING_DIM,
                "learning_rate": current_lr,
                "augmentation": AUGMENTATION
            }, checkpoint_path)

            print("New best model saved.")

        else:
            epochs_without_improvement += 1
            print(f"No improvement: {epochs_without_improvement}/{PATIENCE}")

        pd.DataFrame(history).to_csv(RESULTS / "cnn_training_history.csv", index=False)

        if epochs_without_improvement >= PATIENCE:
            print("\nEarly stopping.")
            break

    print("\n" + "=" * 65)
    print(f"BEST MODEL — EPOCH {best_epoch}")
    print("=" * 65)

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    print("\nExtracting embeddings using the best model...")

    all_indices = np.arange(len(images))
    embeddings = encode_images(model, images, all_indices, minimum, maximum, device)

    print("Scoring all candidate pairs...")

    pairs["cnn_score"] = score_candidates(model, pairs, embeddings, device)

    comparison = []

    for split in ["val", "test"]:
        candidates = get_split_candidates(pairs, truth, split)

        print("\n" + "=" * 65)
        print(f"{split.upper()} RESULTS")
        print("=" * 65)

        for model_name, score_column in [("SVM", "svm_rbf_score"), ("CNN", "cnn_score")]:
            metrics, details = evaluate(candidates, truth, split, score_column)

            print_metrics(model_name, metrics, details)

            comparison.append({
                "model": model_name,
                "split": split,
                **metrics
            })

            if model_name == "CNN":
                details.to_csv(RESULTS / f"cnn_{split}_division_ranks.csv", index=False)

    comparison = pd.DataFrame(comparison)

    print("\nMODEL COMPARISON")
    columns = ["model", "split", "top_1", "top_3", "top_5", "top_10", "mrr"]
    print(comparison[columns].round(4).to_string(index=False))

    comparison.to_csv(RESULTS / "cnn_model_comparison.csv", index=False)

    pairs[PAIR_KEYS + ["cnn_score"]].to_csv(PROCESSED / "cnn_scored_daughter_pairs.csv", index=False)

    np.save(PROCESSED / "cnn_embeddings.npy", embeddings.numpy())
    image_index.to_csv(PROCESSED / "cnn_embedding_index.csv", index=False)

    plot_training_history(history, best_epoch)
    plot_model_comparison(comparison)

    print("\nSaved CNN checkpoint, candidate scores, embeddings and evaluation results.")
    print(f"Figures saved to {FIGURES}")


if __name__ == "__main__":
    main()