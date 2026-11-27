
import argparse
import json
import sys
from pathlib import Path
from datetime import datetime
import lightning.pytorch as pl
import torch

from src import prepare, labeling, dataset, model, metrics, forecast_eval

# Register safe globals for checkpoint loading (PyTorch 2.6+ weights_only security)
# pytorch-forecasting and related libraries use custom classes that need to be allowlisted
try:
    import pandas as pd
    from pytorch_forecasting.data.encoders import GroupNormalizer, NaNLabelEncoder
    from pytorch_forecasting.metrics import QuantileLoss
    from pytorch_forecasting.data.timeseries import TimeSeriesDataSet

    # Add all necessary classes for checkpoint loading
    safe_classes = [
        GroupNormalizer, NaNLabelEncoder, QuantileLoss, TimeSeriesDataSet,
        pd.DataFrame, pd.Series, pd.Index, pd.RangeIndex, pd.DatetimeIndex
    ]
    torch.serialization.add_safe_globals(safe_classes)
except (ImportError, AttributeError):
    # Older PyTorch versions don't have add_safe_globals
    pass


# Default configuration (can be overridden by CLI or JSON)
DEFAULT_CONFIG = {
    "encoder_length": 8,  # Reduced from 16 to minimize data loss
    "decoder_length": 4,  # Reduced from 8 to match encoder reduction
    "batch_size": 64,
    "max_epochs": 100,
    "patience": 3,  # Early stopping patience (SPEC.md §8)
    "checkpoint_path": "models/hypoxia_tft",
    "train_split_ratio": 0.8,
}


def save_training_metadata(
    checkpoint_path: str,
    hyperparameters: dict,
    features_used: list,
    weight_config: dict,
    dataset_info: dict,
):
    """Save training configuration alongside checkpoint for reproducibility.

    Per BUILD_PLAN.md Phase 8: "Log which features were used (Phase 5 output) and the
    weight-tier configuration (Phase 4) alongside the checkpoint, so a saved model is
    reproducible without re-reading source code."

    Args:
        checkpoint_path: Directory where checkpoint is saved
        hyperparameters: Model hyperparameters used
        features_used: List of feature column names
        weight_config: Threshold and weight tier configuration
        dataset_info: Dataset statistics (train/val sizes, date ranges, etc.)
    """
    metadata = {
        "training_date": datetime.now().isoformat(),
        "hyperparameters": hyperparameters,
        "features": features_used,
        "weight_configuration": weight_config,
        "dataset_info": dataset_info,
    }

    metadata_path = Path(checkpoint_path) / "training_metadata.json"
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Training metadata saved to: {metadata_path}")


def main():
    parser = argparse.ArgumentParser(description="Train weighted hypoxia prediction model")

    # Model hyperparameters (SPEC.md §7)
    parser.add_argument("--hidden-size", type=int, default=None,
                        help="TFT hidden size (default: 16)")
    parser.add_argument("--attention-head-size", type=int, default=None,
                        help="TFT attention head size (default: 1)")
    parser.add_argument("--dropout", type=float, default=None,
                        help="Dropout rate (default: 0.1)")
    parser.add_argument("--hidden-continuous-size", type=int, default=None,
                        help="Hidden continuous size (default: 8)")
    parser.add_argument("--learning-rate", type=float, default=None,
                        help="Learning rate (default: 0.03)")
    parser.add_argument("--lstm-layers", type=int, default=None,
                        help="Number of LSTM layers (default: 1)")
    parser.add_argument("--gradient-clip-val", type=float, default=None,
                        help="Gradient clipping value (default: 0.1)")

    # Dataset parameters
    # default=None so values from --load-hyperparameters can fill them; explicit CLI
    # values still win. Fallbacks come from DEFAULT_CONFIG.
    parser.add_argument("--encoder-length", type=int, default=None,
                        help=f"Encoder (lookback) length in weeks (default: {DEFAULT_CONFIG['encoder_length']})")
    parser.add_argument("--decoder-length", type=int, default=None,
                        help=f"Decoder (forecast) length in weeks (default: {DEFAULT_CONFIG['decoder_length']})")
    parser.add_argument("--batch-size", type=int, default=None,
                        help=f"Training batch size (default: {DEFAULT_CONFIG['batch_size']})")

    # Training parameters
    parser.add_argument("--max-epochs", type=int, default=DEFAULT_CONFIG["max_epochs"],
                        help="Maximum training epochs")
    parser.add_argument("--patience", type=int, default=DEFAULT_CONFIG["patience"],
                        help="Early stopping patience")
    parser.add_argument("--checkpoint-path", type=str, default=DEFAULT_CONFIG["checkpoint_path"],
                        help="Fixed checkpoint directory path")

    # Load hyperparameters from JSON (from tune_hyperparameters.py)
    parser.add_argument("--load-hyperparameters", type=str, default=None,
                        help="Load hyperparameters from JSON file (overrides individual args)")

    # Data split
    parser.add_argument("--train-split-ratio", type=float, default=DEFAULT_CONFIG["train_split_ratio"],
                        help="Train/val split ratio")

    # Misc
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--no-reanalysis", action="store_true",
                        help="Disable Copernicus reanalysis gap-filling")
    parser.add_argument("--start-date", type=str, default=prepare.MODEL_START_DATE,
                        help="Drop rows before this date")
    parser.add_argument("--filled-target-weight", type=float, default=None,
                        help="Loss weight multiplier for interpolated/reanalysis O2 targets "
                             f"(default: {labeling.FILLED_TARGET_WEIGHT})")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers")

    args = parser.parse_args()

    pl.seed_everything(args.seed, workers=True)

    import torch
    import os
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

    if args.load_hyperparameters:
        print(f"Loading hyperparameters from: {args.load_hyperparameters}")
        with open(args.load_hyperparameters, "r") as f:
            tuned_config = json.load(f)
            tuned_hyperparameters = tuned_config["hyperparameters"]

        # Tuned values fill every argument the user did not set explicitly on the CLI
        # (previously encoder_length/decoder_length/batch_size were silently ignored
        # because their CLI defaults were not None).
        for key, value in tuned_hyperparameters.items():
            if getattr(args, key, None) is None:
                setattr(args, key, value)
                print(f"  {key} = {value} (tuned)")

    for key in ("encoder_length", "decoder_length", "batch_size"):
        if getattr(args, key) is None:
            setattr(args, key, DEFAULT_CONFIG[key])

    hyperparameters = {}
    for key in ["hidden_size", "attention_head_size", "dropout", "hidden_continuous_size",
                "learning_rate", "lstm_layers", "gradient_clip_val"]:
        value = getattr(args, key, None)
        if value is not None:
            hyperparameters[key] = value

    if not hyperparameters:
        hyperparameters = model.DEFAULT_HYPERPARAMETERS.copy()

    print("="*80)
    print("WEIGHTED HYPOXIA PREDICTION MODEL TRAINING")
    print("="*80)
    print(f"\nHyperparameters:")
    for key, value in hyperparameters.items():
        print(f"  {key}: {value}")

    print(f"\nDataset configuration:")
    print(f"  Encoder length: {args.encoder_length} weeks")
    print(f"  Decoder length: {args.decoder_length} weeks")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Train/val split: {args.train_split_ratio:.0%}/{1-args.train_split_ratio:.0%}")

    print(f"\nTraining configuration:")
    print(f"  Max epochs: {args.max_epochs}")
    print(f"  Early stopping patience: {args.patience}")
    print(f"  Checkpoint path: {args.checkpoint_path}")
    print("\n" + "-"*80)
    print("Phases 2-5: Ingestion, weekly resampling, labeling, features")
    print("-"*80)
    df_labeled = prepare.build_model_frame(
        use_reanalysis=not args.no_reanalysis,
        start_date=args.start_date,
        filled_target_weight=args.filled_target_weight,
    )

    # Print weight statistics
    filled_w = (args.filled_target_weight if args.filled_target_weight is not None
                else labeling.FILLED_TARGET_WEIGHT)
    weight_config = {
        "thresholds": labeling.THRESHOLDS,
        "tier_weights": labeling.TIER_WEIGHTS,
        "filled_target_weight": filled_w,
    }
    print(f"\nWeight configuration:")
    print(f"  Thresholds: {labeling.THRESHOLDS}")
    print(f"  Tier weights: {labeling.TIER_WEIGHTS}")
    print(f"  Filled (interpolated/reanalysis) target weight: {filled_w}")

    # Phase 6: Dataset construction
    print("\n" + "-"*80)
    print("Phase 6: Dataset Construction")
    print("-"*80)
    train_df, val_df = dataset.split_train_validation(
        df_labeled,
        train_ratio=args.train_split_ratio
    )
    print(f"Train samples: {len(train_df)}")
    print(f"Val samples: {len(val_df)}")

    # Create dataloaders
    train_dl, val_dl, training_dataset = dataset.create_dataloaders(
        train_df,
        val_df,
        batch_size=args.batch_size,
        encoder_length=args.encoder_length,
        decoder_length=args.decoder_length,
        num_workers=args.num_workers,
    )

    # Sanity check batch weights
    print("\nSanity checking batch weights...")
    weight_check = dataset.sanity_check_batch_weights(train_dl)
    if weight_check["weight_present"]:
        print(f"  Weight tensor present in batches")
        print(f"  Mean weight (hypoxic): {weight_check['mean_weight_hypoxic']:.2f}")
        print(f"  Mean weight (normoxic): {weight_check['mean_weight_normoxic']:.2f}")
        print(f"  Ratio: {weight_check['weight_ratio']:.2f}x")
    else:
        print(f"  WARNING: Weight tensor not found in batches!")
        sys.exit(1)

    # Phase 7: Model training
    print("\n" + "-"*80)
    print("Phase 7: Model Training")
    print("-"*80)

    # Features the model ACTUALLY uses (previously the metadata listed every dataframe
    # column, e.g. the *_source flags, which were never model inputs)
    feature_cols = list(training_dataset.reals) + list(training_dataset.categoricals)
    print(f"Model inputs ({len(feature_cols)}): {', '.join(feature_cols)}")

    # Create model
    tft = model.create_tft_model(training_dataset, hyperparameters=hyperparameters)
    print(f"Model created: {tft.__class__.__name__}")

    # Create trainer
    trainer = model.create_trainer(
        max_epochs=args.max_epochs,
        patience=args.patience,
        gradient_clip_val=hyperparameters.get("gradient_clip_val", 0.1),
        checkpoint_path=args.checkpoint_path,
    )

    # Save training metadata before training
    dataset_info = {
        "total_samples": len(df_labeled),
        "train_samples": len(train_df),
        "val_samples": len(val_df),
        "date_range": {
            "start": str(df_labeled["Date"].min()),
            "end": str(df_labeled["Date"].max()),
        },
        "train_date_range": {
            "start": str(train_df["Date"].min()),
            "end": str(train_df["Date"].max()),
        },
        "val_date_range": {
            "start": str(val_df["Date"].min()),
            "end": str(val_df["Date"].max()),
        },
        "encoder_length": args.encoder_length,
        "decoder_length": args.decoder_length,
        "batch_size": args.batch_size,
        "start_date": args.start_date,
        "use_reanalysis": not args.no_reanalysis,
        "scored_observations": {
            name: int(part["O2_observed"].sum()) if "O2_observed" in part else len(part)
            for name, part in (("train", train_df), ("val", val_df))
        },
    }

    save_training_metadata(
        checkpoint_path=args.checkpoint_path,
        hyperparameters=hyperparameters,
        features_used=feature_cols,
        weight_config=weight_config,
        dataset_info=dataset_info,
    )

    # Train
    print("\nStarting training...")
    trainer.fit(tft, train_dataloaders=train_dl, val_dataloaders=val_dl)

    # Training complete
    print("\n" + "="*80)
    print("TRAINING COMPLETE")
    print("="*80)
    # Use the file THIS run actually wrote (not a hard-coded name that may be a stale
    # checkpoint from an earlier run). Downstream steps (notebook, generate_full_predictions,
    # app) load best_model.ckpt, so make sure that name holds this run's model.
    canonical_path = Path(args.checkpoint_path) / "best_model.ckpt"
    written = trainer.checkpoint_callback.best_model_path
    best_model_path = Path(written) if written else None
    if best_model_path is not None and best_model_path.exists() and best_model_path != canonical_path:
        import shutil
        shutil.copy2(best_model_path, canonical_path)
        print(f"Copied {best_model_path.name} -> {canonical_path.name}")
        best_model_path = canonical_path
    print(f"Best model checkpoint: {best_model_path}")
    print(f"Training metadata: {args.checkpoint_path}/training_metadata.json")
    dataset_info["checkpoint_file"] = str(best_model_path)

    # Honest evaluation of the best checkpoint: forecasts mapped to the week they predict,
    # scored on real O2 observations only, next to the persistence/climatology baselines.
    # (Lightning's val_MAE/val_RMSE are averaged per batch over ALL weeks incl. imputed
    # ones and are not comparable to these numbers.)
    print("\nEvaluating best checkpoint (real observations only)...")
    best = tft
    if best_model_path is not None and best_model_path.exists():
        try:
            best = forecast_eval.load_model(str(best_model_path))
        except Exception as e:
            print(f"Warning: could not load {best_model_path} ({e}); evaluating the in-memory model.")
    else:
        print("Warning: no checkpoint was written this run; evaluating the in-memory model.")
    forecasts = forecast_eval.predict_windows(best, df_labeled)
    table = forecast_eval.attach_truth_and_baselines(forecasts, df_labeled, val_df["Date"].min())
    results = metrics.evaluate_forecast_table(table)
    metrics.print_forecast_report(results)

    if "validation" in results["overall"]:
        v = results["overall"]["validation"]
        dataset_info["validation_result"] = {
            "mae": v["model"]["mae"],
            "rmse": v["model"]["rmse"],
            "bias": v["model"]["bias"],
            "picp_p10_p90": v["picp_p10_p90"],
            "persistence_mae": v["baselines"].get("persistence", {}).get("mae"),
            "climatology_mae": v["baselines"].get("climatology", {}).get("mae"),
            "n_scored": v["n"],
        }
        save_training_metadata(
            checkpoint_path=args.checkpoint_path,
            hyperparameters=hyperparameters,
            features_used=feature_cols,
            weight_config=weight_config,
            dataset_info=dataset_info,
        )

    print("\nTraining pipeline complete!")


if __name__ == "__main__":
    main()
