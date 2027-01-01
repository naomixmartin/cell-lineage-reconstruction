import json
import math
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import train_temporal_association as v1
import train_temporal_association_v2 as v2

DEVICE = v2.DEVICE
NUM_HEADS = 4
ENCODER_LAYERS = 2
FEEDFORWARD_DIM = 256
TRANSFORMER_DROPOUT = 0.1
MAX_SEQUENCE_LENGTH = 128


class TemporalTransformerModel(v2.MotherCentricAssociationModel):
    def __init__(self, normalization="batchnorm", norm_groups=8, dropout=0.3):
        super().__init__(normalization, norm_groups, dropout)

        del self.gru

        dimension = v2.EMBEDDING_DIM

        positions = torch.arange(MAX_SEQUENCE_LENGTH, dtype=torch.float32).unsqueeze(1)
        frequencies = torch.exp(torch.arange(0, dimension, 2, dtype=torch.float32) * (-math.log(10000.0) / dimension))

        positional_encoding = torch.zeros(MAX_SEQUENCE_LENGTH, dimension)
        positional_encoding[:, 0::2] = torch.sin(positions * frequencies)
        positional_encoding[:, 1::2] = torch.cos(positions * frequencies)

        self.register_buffer("positional_encoding", positional_encoding.unsqueeze(0))

        self.temporal_encoder = nn.Sequential(*[nn.TransformerEncoderLayer(d_model=dimension, nhead=NUM_HEADS, dim_feedforward=FEEDFORWARD_DIM, dropout=TRANSFORMER_DROPOUT, activation="relu", batch_first=True, norm_first=False) for _ in range(ENCODER_LAYERS)])

    def encode_temporal(self, embeddings):
        sequence_length = embeddings.shape[1]

        if sequence_length > MAX_SEQUENCE_LENGTH:
            raise ValueError(f"Sequence length {sequence_length} exceeds maximum positional encoding length.")

        embeddings = embeddings + self.positional_encoding[:, :sequence_length]
        outputs = self.temporal_encoder(embeddings)

        return outputs.mean(dim=1)

    def score_pairs(self, context, tracks, geometry, pairs):
        daughter_a = tracks[:, pairs[:, 0]]
        daughter_b = tracks[:, pairs[:, 1]]

        mother = tracks[:, 0:1].expand(-1, len(pairs), -1)
        context = context[:, None].expand(-1, len(pairs), -1)

        geometry_a = geometry[:, pairs[:, 0]]
        geometry_b = geometry[:, pairs[:, 1]]

        pair_features = torch.cat([context, mother, daughter_a + daughter_b, torch.abs(daughter_a - daughter_b), geometry_a + geometry_b, torch.abs(geometry_a - geometry_b)], dim=-1)

        embeddings = self.pair_projection(pair_features).transpose(0, 1).contiguous()
        representation = self.encode_temporal(embeddings)

        return self.classifier(representation).squeeze(-1)


def transformer_sanity_check(dataset, model):
    v2.sanity_check(dataset, model)

    model.eval()

    embeddings = torch.linspace(-1, 1, steps=3 * 20 * v2.EMBEDDING_DIM, device=DEVICE).reshape(3, 20, v2.EMBEDDING_DIM)

    with torch.no_grad():
        positioned = embeddings + model.positional_encoding[:, :20]
        outputs = model.temporal_encoder(positioned)
        representation = model.encode_temporal(embeddings)

    assert positioned.shape == embeddings.shape
    assert outputs.shape == embeddings.shape
    assert representation.shape == (3, v2.HIDDEN_DIM)
    assert torch.isfinite(outputs).all()
    assert torch.isfinite(representation).all()
    assert not torch.allclose(model.positional_encoding[:, 0], model.positional_encoding[:, 1])
    assert torch.allclose(representation, outputs.mean(dim=1), atol=1e-5, rtol=1e-5)

    print("\nTEMPORAL TRANSFORMER SANITY CHECK")
    print(f"Input embeddings: {tuple(embeddings.shape)}")
    print(f"Position-encoded embeddings: {tuple(positioned.shape)}")
    print(f"Transformer outputs: {tuple(outputs.shape)}")
    print(f"Pooled representation: {tuple(representation.shape)}")
    print("Positional encoding: Passed")
    print("Temporal mean pooling: Passed")
    print("Temporal Transformer sanity check passed.")


def main():
    args = v2.parse_args()

    if not args.run_name.startswith("temporal_cnn_gru_v4b"):
        raise ValueError("Use a run name beginning with temporal_cnn_gru_v4b.")

    v2.configure_paths(args)

    configuration = {**v2.get_configuration(args), "architecture": "mother_centric_cnn_transformer_v4b", "num_heads": NUM_HEADS, "encoder_layers": ENCODER_LAYERS, "feedforward_dim": FEEDFORWARD_DIM, "transformer_dropout": TRANSFORMER_DROPOUT, "positional_encoding": "sinusoidal", "max_sequence_length": MAX_SEQUENCE_LENGTH, "temporal_aggregation": "mean_pooling"}

    v1.set_seed(args.seed)

    print("=" * 70)
    print("MOTHER-CENTRIC TEMPORAL CNN + TRANSFORMER V4B")
    print("=" * 70)
    print(json.dumps(configuration, indent=2))
    print(f"Device: {DEVICE}")
    print(f"Crop size: {v2.CROP_SIZE}")
    print(f"Context frames: {v2.CONTEXT_FRAMES}")
    print(f"Maximum epochs: {args.epochs}")
    print(f"Checkpoint directory: {v2.MODELS}")
    print(f"Results directory: {v2.RESULTS}")
    print("Loss: Listwise softmax ranking")
    print("Mixed precision: Disabled")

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
        checkpoint = torch.load(v2.LATEST_CHECKPOINT, map_location=DEVICE, weights_only=False)

        if checkpoint["configuration"] != configuration:
            raise ValueError("Resume configuration mismatch.")

        minimum, maximum = checkpoint["minimum"], checkpoint["maximum"]
    else:
        normalization = pd.read_csv(v1.RESULTS / "normalization.csv")
        minimum = float(normalization.iloc[0]["minimum"])
        maximum = float(normalization.iloc[0]["maximum"])

    if not np.isfinite([minimum, maximum]).all() or maximum <= minimum:
        raise ValueError("Invalid fluorescence normalization bounds.")

    print(f"\nNormalization bounds: {minimum:.3f}/{maximum:.3f}")

    train = v2.inspect_training_groups(train)

    train_dataset = v2.MotherGroupDataset(train, frame_lookup, mask_lookup, minimum, maximum, augment=True)
    val_dataset = v2.MotherGroupDataset(val, frame_lookup, mask_lookup, minimum, maximum, augment=False)
    test_dataset = v2.MotherGroupDataset(test, frame_lookup, mask_lookup, minimum, maximum, augment=False)

    print(f"\nTraining mothers: {len(train_dataset)}")
    print(f"Validation mothers: {len(val_dataset)}")
    print(f"Test mothers: {len(test_dataset)}")

    model = TemporalTransformerModel(args.normalization, args.norm_groups, args.dropout).to(DEVICE)

    total_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    transformer_parameters = sum(p.numel() for p in model.temporal_encoder.parameters() if p.requires_grad)

    print(f"Trainable parameters: {total_parameters:,}")
    print(f"Transformer parameters: {transformer_parameters:,}")

    transformer_sanity_check(train_dataset, model)
    v1.FRAME_CACHE.clear()

    if args.sanity_only:
        print("\nSanity-only run complete.")
        return

    v2.MODELS.mkdir(parents=True, exist_ok=True)
    v2.RESULTS.mkdir(parents=True, exist_ok=True)

    run_configuration = {**configuration, "epochs": args.epochs, "crop_size": v2.CROP_SIZE, "context_frames": v2.CONTEXT_FRAMES, "embedding_dim": v2.EMBEDDING_DIM, "trainable_parameters": total_parameters, "transformer_parameters": transformer_parameters, "loss": "listwise_softmax", "mixed_precision": False}

    (v2.RESULTS / "config.json").write_text(json.dumps(run_configuration, indent=2) + "\n")
    pd.DataFrame([{"minimum": minimum, "maximum": maximum}]).to_csv(v2.RESULTS / "normalization.csv", index=False)

    train_loader = v2.make_loader(train_dataset, args.batch_size, True, args.num_workers)
    val_loader = v2.make_loader(val_dataset, args.batch_size, False, args.num_workers)
    test_loader = v2.make_loader(test_dataset, args.batch_size, False, args.num_workers)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=args.scheduler_factor, patience=args.scheduler_patience)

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

    v1.print_metrics("SVM VALIDATION BASELINE", v1.ranking_metrics(val, "svm_rbf_score", v2.EXPECTED_DIVISIONS["val"]))

    for epoch in range(start_epoch, args.epochs + 1):
        start = time.time()

        if DEVICE.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        train_start = time.time()
        train_loss = v2.train_epoch(model, train_loader, optimizer, epoch)
        train_seconds = time.time() - train_start

        val_start = time.time()
        val_predictions, val_loss = v2.predict(model, val_loader, f"Epoch {epoch:02d} validation")
        val_seconds = time.time() - val_start

        metrics = v1.ranking_metrics(val_predictions, "cnn_gru_score", v2.EXPECTED_DIVISIONS["val"])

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

        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_top1": metrics["top1"], "val_top3": metrics["top3"], "val_top5": metrics["top5"], "val_top10": metrics["top10"], "val_mrr": metrics["mrr"], "learning_rate": lr, "train_seconds": train_seconds, "val_seconds": val_seconds, "elapsed_seconds": elapsed, "peak_gpu_memory_gib": peak_memory})

        state = {"epoch": epoch, "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(), "scheduler_state_dict": scheduler.state_dict(), "minimum": minimum, "maximum": maximum, "best_mrr": best_mrr, "best_epoch": best_epoch, "epochs_without_improvement": epochs_without_improvement, "history": history, "crop_size": v2.CROP_SIZE, "context_frames": v2.CONTEXT_FRAMES, "architecture": "mother_centric_cnn_transformer_v4b", "configuration": configuration}

        if improved:
            v2.atomic_save(state, v2.CHECKPOINT)

        v2.atomic_save(state, v2.LATEST_CHECKPOINT)
        pd.DataFrame(history).to_csv(v2.RESULTS / "training_history.csv", index=False)
        v2.plot_history(history)

        print(f"Epoch {epoch:02d} | train={train_loss:.4f} | val={val_loss:.4f} | top1={metrics['top1'] * 100:.2f}% | top3={metrics['top3'] * 100:.2f}% | top5={metrics['top5'] * 100:.2f}% | top10={metrics['top10'] * 100:.2f}% | MRR={metrics['mrr']:.4f} | lr={lr:.6f} | {elapsed / 60:.1f} min{' | BEST' if improved else ''}")
        print(f"Training: {train_seconds / 60:.2f} min | Validation: {val_seconds / 60:.2f} min | Peak GPU memory: {peak_memory:.2f} GiB")

        if epochs_without_improvement >= args.early_stopping_patience:
            print(f"\nEarly stopping at epoch {epoch}")
            break

    print(f"\nBest epoch: {best_epoch}")
    print(f"Best validation MRR: {best_mrr:.4f}")

    checkpoint = torch.load(v2.CHECKPOINT, map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    v2.evaluate(model, val_loader, test_loader)

    print(f"\nBest model saved to {v2.CHECKPOINT}")
    print(f"Results saved to {v2.RESULTS}")


if __name__ == "__main__":
    main()