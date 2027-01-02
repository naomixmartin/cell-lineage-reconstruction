import json
import time
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm
import train_temporal_association as v1
import train_temporal_association_v2 as v2
import train_association as classical

FEATURES = classical.FEATURES
PAIR_KEYS = classical.KEYS
FEATURE_EMBEDDING_DIM = 32
DEVICE = v2.DEVICE


def attach_features(candidates):
    tracks = pd.read_csv(classical.DATA / "tracks.csv")
    pairs = candidates[PAIR_KEYS].copy()

    if pairs.duplicated().any():
        raise ValueError("Duplicate candidate pairs.")

    features = classical.build_features(tracks, pairs)
    candidates = candidates.merge(features[PAIR_KEYS + FEATURES], on=PAIR_KEYS, how="left", validate="one_to_one", indicator=True)

    if not candidates["_merge"].eq("both").all():
        raise ValueError("Missing handcrafted features.")

    return candidates.drop(columns="_merge")


class FusionDataset(v2.MotherGroupDataset):
    def __init__(self, candidates, frame_lookup, mask_lookup, minimum, maximum, preprocessor, augment=False):
        super().__init__(candidates, frame_lookup, mask_lookup, minimum, maximum, augment)
        self.numeric_features = preprocessor.transform(self.candidates[FEATURES]).astype(np.float32)

        if not np.isfinite(self.numeric_features).all():
            raise ValueError("Non-finite numerical features.")

    def __getitem__(self, index):
        group = super().__getitem__(index)
        group["numeric_features"] = torch.from_numpy(self.numeric_features[group["indices"].numpy()])
        return group


class FusionAssociationModel(v2.MotherCentricAssociationModel):
    def __init__(self, numeric_dim, normalization="batchnorm", norm_groups=8, dropout=0.3):
        super().__init__(normalization, norm_groups, dropout)

        self.feature_encoder = nn.Sequential(nn.Linear(numeric_dim, FEATURE_EMBEDDING_DIM), nn.ReLU(inplace=True))
        self.classifier = nn.Sequential(nn.Linear(v2.HIDDEN_DIM + FEATURE_EMBEDDING_DIM, 64), nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(64, 1))

    def score_pairs(self, context, tracks, geometry, pairs, numeric_features):
        daughter_a = tracks[:, pairs[:, 0]]
        daughter_b = tracks[:, pairs[:, 1]]

        mother = tracks[:, 0:1].expand(-1, len(pairs), -1)
        context = context[:, None].expand(-1, len(pairs), -1)

        geometry_a = geometry[:, pairs[:, 0]]
        geometry_b = geometry[:, pairs[:, 1]]

        pair_features = torch.cat([context, mother, daughter_a + daughter_b, torch.abs(daughter_a - daughter_b), geometry_a + geometry_b, torch.abs(geometry_a - geometry_b)], dim=-1)

        embeddings = self.pair_projection(pair_features).transpose(0, 1).contiguous()
        _, hidden = self.gru(embeddings)

        temporal_embedding = hidden[-1]
        numeric_embedding = self.feature_encoder(numeric_features)
        fused = torch.cat([temporal_embedding, numeric_embedding], dim=-1)

        return self.classifier(fused).squeeze(-1)

    def forward(self, images, masks, geometry, pairs, numeric_features):
        features = self.encoder(images)
        context = self.context_projection(features)
        tracks = self.encode_tracks(features, masks, geometry)

        scores = []

        for start in range(0, len(pairs), v2.PAIR_CHUNK_SIZE):
            end = start + v2.PAIR_CHUNK_SIZE
            scores.append(self.score_pairs(context, tracks, geometry, pairs[start:end], numeric_features[start:end]))

        return torch.cat(scores)


def forward_group(model, group):
    return model(group["images"], group["masks"], group["geometry"], group["pairs"], group["numeric_features"])


def sanity_check(dataset, model):
    group = v2.move_group(dataset[0])

    print("\nV3 SANITY CHECK")

    for key, value in group.items():
        print(f"{key}: shape={tuple(value.shape)}, dtype={value.dtype}")

    assert torch.isfinite(group["images"]).all()
    assert torch.isfinite(group["geometry"]).all()
    assert torch.isfinite(group["numeric_features"]).all()
    assert len(group["numeric_features"]) == len(group["pairs"])

    model.eval()

    with torch.no_grad():
        scores = forward_group(model, group)
        loss = v2.listwise_loss(scores, group["labels"])
        reversed_scores = model(group["images"], group["masks"], group["geometry"], group["pairs"].flip(dims=[1]), group["numeric_features"])

    assert scores.shape == group["labels"].shape
    assert torch.isfinite(scores).all()
    assert loss is not None and torch.isfinite(loss)
    assert torch.allclose(scores, reversed_scores, atol=1e-5, rtol=1e-5)

    print(f"Initial ranking loss: {loss.item():.4f}")
    print(f"Score range: {scores.min().item():.4f} to {scores.max().item():.4f}")
    print("Daughter permutation invariance: Passed")
    print("Sanity check passed.")


def run_epoch(model, loader, description, optimizer=None):
    training = optimizer is not None
    model.train(training)

    predictions = None if training else np.full(len(loader.dataset.candidates), np.nan, dtype=np.float32)
    total_loss, total_groups = 0.0, 0

    progress = tqdm(loader, desc=description, leave=False)

    with torch.set_grad_enabled(training):
        for batch in progress:
            if training:
                optimizer.zero_grad(set_to_none=True)

            for group in batch:
                group = v2.move_group(group)
                logits = forward_group(model, group)
                loss = v2.listwise_loss(logits, group["labels"])

                if not torch.isfinite(logits).all():
                    raise RuntimeError("Non-finite predictions.")

                if training:
                    if loss is None:
                        raise RuntimeError("Unexpected ineligible training group.")

                    (loss / len(batch)).backward()
                else:
                    predictions[group["indices"].numpy()] = logits.cpu().numpy()

                if loss is not None:
                    if not torch.isfinite(loss):
                        raise RuntimeError("Non-finite ranking loss.")

                    total_loss += loss.item()
                    total_groups += 1

                del group, logits, loss

            if training:
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

            if total_groups:
                progress.set_postfix(loss=f"{total_loss / total_groups:.4f}")

    mean_loss = total_loss / max(total_groups, 1)

    if training:
        return mean_loss

    if not np.isfinite(predictions).all():
        raise RuntimeError("Missing predictions.")

    result = loader.dataset.candidates.copy()
    result["cnn_gru_score"] = predictions

    return result, mean_loss


def evaluate(model, val_loader, test_loader):
    comparison, coverage_results, visible_results = [], [], []

    for split, loader in [("val", val_loader), ("test", test_loader)]:
        predictions, _ = run_epoch(model, loader, f"Final {split} evaluation")
        predictions.to_csv(v2.RESULTS / f"{split}_predictions.csv", index=False)

        for score in ["svm_rbf_score", "cnn_gru_score"]:
            metrics = v1.ranking_metrics(predictions, score, v2.EXPECTED_DIVISIONS[split])
            if score != "svm_rbf_score":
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

    comparison.to_csv(v2.RESULTS / "ranking_comparison.csv", index=False)
    coverage_results.to_csv(v2.RESULTS / "coverage_comparison.csv", index=False)
    visible_results.to_csv(v2.RESULTS / "fully_visible_comparison.csv", index=False)

    print("\nFINAL RANKING RESULTS")
    print(comparison[comparison["model"] != "svm_rbf_score"].round(4).to_string(index=False))

    print("\nPERFORMANCE BY GROUND-TRUTH COVERAGE")
    print(coverage_results[coverage_results["model"] != "svm_rbf_score"].round(4).to_string(index=False))

    print("\nFULLY VISIBLE CANDIDATE RESULTS")
    print(visible_results[visible_results["model"] != "svm_rbf_score"].round(4).to_string(index=False))


def main():
    args = v2.parse_args()

    if not args.run_name.startswith("temporal_cnn_gru_v3"):
        raise ValueError("Use a V3 run name beginning with temporal_cnn_gru_v3.")

    v2.configure_paths(args)
    configuration = {**v2.get_configuration(args), "architecture": "mother_centric_cnn_gru_v3", "feature_embedding_dim": FEATURE_EMBEDDING_DIM, "features": FEATURES}

    v1.set_seed(args.seed)

    print("=" * 70)
    print("MOTHER-CENTRIC TEMPORAL CNN + GRU V3: FEATURE FUSION")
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

    candidates, frame_lookup, mask_lookup = v1.load_indexes()
    candidates = v1.prepare_sequences(candidates, frame_lookup)
    candidates = v1.attach_coverage(candidates, mask_lookup)
    candidates = attach_features(candidates)

    train = candidates[(candidates["split"] == "train") & candidates["label"].isin([0, 1])].copy()
    val = candidates[candidates["split"] == "val"].copy()
    test = candidates[candidates["split"] == "test"].copy()

    assert train["label"].eq(1).sum() == 765
    assert train["label"].eq(0).sum() == 6459
    assert len(val) == 22949
    assert len(test) == 21122

    train = v2.inspect_training_groups(train)

    if args.resume:
        checkpoint = torch.load(v2.LATEST_CHECKPOINT, map_location=DEVICE, weights_only=False)

        if checkpoint["configuration"] != configuration:
            raise ValueError("Resume configuration mismatch.")

        minimum, maximum = checkpoint["minimum"], checkpoint["maximum"]
        preprocessor = checkpoint["feature_preprocessor"]
    else:
        normalization = pd.read_csv(v1.RESULTS / "normalization.csv")
        minimum = float(normalization.iloc[0]["minimum"])
        maximum = float(normalization.iloc[0]["maximum"])

        preprocessor = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
        preprocessor.fit(train[FEATURES])

    if not np.isfinite([minimum, maximum]).all() or maximum <= minimum:
        raise ValueError("Invalid fluorescence normalization bounds.")

    feature_names = list(preprocessor.get_feature_names_out(FEATURES))
    numeric_dim = len(feature_names)

    print("\nHANDCRAFTED FEATURES")
    print(f"Original features: {len(FEATURES)}")
    print(f"Features after imputation and indicators: {numeric_dim}")
    print(f"Numerical embedding size: {FEATURE_EMBEDDING_DIM}")
    print(f"Fused embedding size: {v2.HIDDEN_DIM + FEATURE_EMBEDDING_DIM}")
    print(f"Fluorescence normalization: {minimum:.3f}/{maximum:.3f}")

    print("\nMissing feature values:")
    print(train[FEATURES].isna().sum().to_string())

    train_dataset = FusionDataset(train, frame_lookup, mask_lookup, minimum, maximum, preprocessor, augment=True)
    val_dataset = FusionDataset(val, frame_lookup, mask_lookup, minimum, maximum, preprocessor, augment=False)
    test_dataset = FusionDataset(test, frame_lookup, mask_lookup, minimum, maximum, preprocessor, augment=False)

    print(f"\nTraining mothers: {len(train_dataset)}")
    print(f"Validation mothers: {len(val_dataset)}")
    print(f"Test mothers: {len(test_dataset)}")

    model = FusionAssociationModel(numeric_dim, args.normalization, args.norm_groups, args.dropout).to(DEVICE)

    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    sanity_check(train_dataset, model)
    v1.FRAME_CACHE.clear()

    if args.sanity_only:
        print("\nSanity-only run complete.")
        return

    v2.MODELS.mkdir(parents=True, exist_ok=True)
    v2.RESULTS.mkdir(parents=True, exist_ok=True)

    run_configuration = {**configuration, "epochs": args.epochs, "numeric_dim": numeric_dim, "transformed_features": feature_names, "crop_size": v2.CROP_SIZE, "context_frames": v2.CONTEXT_FRAMES, "loss": "listwise_softmax", "mixed_precision": False}

    (v2.RESULTS / "config.json").write_text(json.dumps(run_configuration, indent=2) + "\n")
    pd.DataFrame([{"minimum": minimum, "maximum": maximum}]).to_csv(v2.RESULTS / "normalization.csv", index=False)
    joblib.dump(preprocessor, v2.RESULTS / "feature_preprocessor.joblib")

    train_loader = v2.make_loader(train_dataset, args.batch_size, True, args.num_workers)
    val_loader = v2.make_loader(val_dataset, args.batch_size, False, args.num_workers)
    test_loader = v2.make_loader(test_dataset, args.batch_size, False, args.num_workers)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=args.scheduler_factor, patience=args.scheduler_patience)

    best_mrr = -np.inf
    best_epoch, epochs_without_improvement = 0, 0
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

    for epoch in range(start_epoch, args.epochs + 1):
        start = time.time()

        if DEVICE.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        train_start = time.time()
        train_loss = run_epoch(model, train_loader, f"Epoch {epoch:02d} train", optimizer)
        train_seconds = time.time() - train_start

        val_start = time.time()
        val_predictions, val_loss = run_epoch(model, val_loader, f"Epoch {epoch:02d} validation")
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

        state = {"epoch": epoch, "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(), "scheduler_state_dict": scheduler.state_dict(), "feature_preprocessor": preprocessor, "numeric_dim": numeric_dim, "minimum": minimum, "maximum": maximum, "best_mrr": best_mrr, "best_epoch": best_epoch, "epochs_without_improvement": epochs_without_improvement, "history": history, "crop_size": v2.CROP_SIZE, "context_frames": v2.CONTEXT_FRAMES, "architecture": "mother_centric_cnn_gru_v3", "configuration": configuration}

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

    evaluate(model, val_loader, test_loader)

    print(f"\nBest model saved to {v2.CHECKPOINT}")
    print(f"Results saved to {v2.RESULTS}")


if __name__ == "__main__":
    main()