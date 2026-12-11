"""Hyperparameter tuning with Optuna for the weighted TFT model.

Per SPEC.md §7 / BUILD_PLAN.md Phase 7 the model is re-tuned for the weighted objective.

Objective "hypoxia" (default): the trial score is built around hypoxia detection on
the validation split, with one forecast per measured week (the most recently issued) -
see metrics.hypoxia_objective(). It adds the error of the P50 forecast on the hypoxic
weeks (accurate where it matters) to 100 x (1 - average precision) of "actual < 60"
(hypoxic weeks ranked above the rest). The overall MAE is dominated by normoxic weeks
and is therefore not tuned on.

Other objectives: "mae" (validation MAE of P50 on real O2 observations, all horizons)
and "tier_mae" (mean of the per-tier MAEs, each tier counting equally).

Forecasts are genuine ones throughout (src/forecast_eval.without_future_inputs): the
model never gets the inputs of the weeks it predicts. That holds for the validation
loss used for early stopping and for the score a trial is judged by. The weighted
val_loss itself is not what Optuna minimises: it mixes the tier weights into the score
and was not comparable across settings.

Usage:
    python tune_hyperparameters.py --n-trials 50 --output tuned_hyperparameters.json
"""

import argparse
import json
import tempfile
import numpy as np
import optuna
from optuna.samplers import TPESampler
import lightning.pytorch as pl
from pathlib import Path

from src import prepare, dataset, model, metrics, forecast_eval

# Set in main(). Data is prepared ONCE per process and shared by all trials.
CONFIG = {
    "use_reanalysis": True,
    "start_date": prepare.MODEL_START_DATE,
    "filled_target_weight": None,
    "decoder_length": 4,
    "objective": "hypoxia",
    "max_epochs": 30,
}
_DATA = {}


def _get_data():
    if not _DATA:
        df = prepare.build_model_frame(
            use_reanalysis=CONFIG["use_reanalysis"],
            start_date=CONFIG["start_date"],
            filled_target_weight=CONFIG["filled_target_weight"],
        )
        train_df, val_df = dataset.split_train_validation(df, train_ratio=0.8)
        _DATA.update(df=df, train_df=train_df, val_df=val_df)
    return _DATA["df"], _DATA["train_df"], _DATA["val_df"]


def score_model(tft, df, val_df, objective: str = "mae") -> tuple[float, dict]:
    """Validation score on real observations + a few diagnostics for the Optuna log."""
    fc = forecast_eval.predict_windows(tft, df, min_prediction_idx=int(val_df["Time_Idx"].min()))
    table = forecast_eval.attach_truth_and_baselines(fc, df, val_df["Date"].min())
    res = metrics.evaluate_forecast_table(table)
    v = res["overall"].get("validation")
    if v is None or v["n"] == 0:
        return float("inf"), {}
    tier_maes = [b["mae"] for b in v["stratified"].values() if b.get("n_samples", 0) > 0]
    info = {
        "val_mae": v["model"]["mae"],
        "val_rmse": v["model"]["rmse"],
        "val_bias": v["model"]["bias"],
        "val_picp": v["picp_p10_p90"],
        "val_tier_mae": float(np.mean(tier_maes)) if tier_maes else float("nan"),
        "val_hypoxia_recall": v["hypoxia_detection"]["P50<60"]["recall"],
        "val_hypoxia_precision": v["hypoxia_detection"]["P50<60"]["precision"],
        "climatology_mae": v["baselines"].get("climatology", {}).get("mae"),
        "persistence_mae": v["baselines"].get("persistence", {}).get("mae"),
        "n_scored": v["n"],
    }
    # Hypoxia detection with one forecast per measured week (the goal the model is
    # tuned for). Next to the model: the same for the seasonal climatology, so the log
    # shows directly whether a trial finds more hypoxic weeks than that baseline.
    scored = table[table["Observed"] == 1] if "Observed" in table.columns else table
    hyp = metrics.hypoxia_objective(
        metrics.freshest_forecasts(scored[scored["Split"] == "validation"]))
    report = res["hypoxia_week_level"]["by_split"]["validation"]
    info.update({
        "val_hypoxia_score": hyp["score"],
        "val_hypoxia_average_precision": hyp["average_precision"],
        "val_hypoxic_week_mae": hyp["hypoxic_mae"],
        "val_hypoxia_recall_week": hyp["recall"],
        "val_hypoxia_precision_week": hyp["precision"],
        "val_hypoxia_missed_weeks": hyp["missed_weeks"],
        "climatology_hypoxia_average_precision": report["average_precision"].get("climatology"),
        "climatology_hypoxic_week_mae": report["hypoxic_week_mae"].get("climatology"),
    })
    if objective == "hypoxia":
        score = hyp["score"]
    elif objective == "tier_mae":
        score = info["val_tier_mae"]
    else:
        score = info["val_mae"]
    return float(score), info


def objective(trial: optuna.Trial) -> float:
    """Train one TFT with trial hyperparameters; return the validation score (lower = better)."""
    hyperparameters = {
        "hidden_size": trial.suggest_int("hidden_size", 8, 64, step=8),
        "attention_head_size": trial.suggest_int("attention_head_size", 1, 4),
        "dropout": trial.suggest_float("dropout", 0.0, 0.3),
        "hidden_continuous_size": trial.suggest_int("hidden_continuous_size", 4, 32, step=4),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 3e-2, log=True),
        "lstm_layers": trial.suggest_int("lstm_layers", 1, 2),
        # Narrowed from 0.01-1.0: the last run picked 0.0117, which clips nearly every
        # update to a tiny fixed-size step.
        "gradient_clip_val": trial.suggest_float("gradient_clip_val", 0.1, 1.0, log=True),
    }
    # Up to a full seasonal cycle of history (52 weekly steps). The decoder stays fixed
    # at the operational horizon so trials are scored on the same task.
    encoder_length = trial.suggest_categorical("encoder_length", [8, 13, 26, 52])
    decoder_length = CONFIG["decoder_length"]
    batch_size = trial.suggest_categorical("batch_size", [32, 64, 128])

    df, train_df, val_df = _get_data()

    try:
        train_dl, val_dl, training_dataset = dataset.create_dataloaders(
            train_df,
            val_df,
            batch_size=batch_size,
            encoder_length=encoder_length,
            decoder_length=decoder_length,
            num_workers=0,
        )
    except AssertionError as e:
        if "filters should not remove entries all entries" in str(e):
            print(f"[Trial {trial.number}] Skipping: encoder_length={encoder_length} too large")
            raise optuna.TrialPruned()
        raise

    tft = model.create_tft_model(training_dataset, hyperparameters=hyperparameters)

    with tempfile.TemporaryDirectory() as ckpt_dir:
        checkpoint = pl.callbacks.ModelCheckpoint(
            dirpath=ckpt_dir, filename="best", monitor="val_loss", mode="min", save_top_k=1
        )
        trainer = pl.Trainer(
            max_epochs=CONFIG["max_epochs"],
            accelerator="auto",
            gradient_clip_val=hyperparameters["gradient_clip_val"],
            enable_progress_bar=False,
            enable_model_summary=False,
            logger=False,
            callbacks=[
                pl.callbacks.EarlyStopping(monitor="val_loss", patience=5, mode="min"),
                checkpoint,
            ],
        )
        print(f"[Trial {trial.number}] encoder={encoder_length} batch={batch_size} {hyperparameters}")
        trainer.fit(tft, train_dataloaders=train_dl, val_dataloaders=val_dl)

        # Score the best epoch, not whatever epoch early stopping ended on
        if checkpoint.best_model_path:
            tft = forecast_eval.load_model(checkpoint.best_model_path)
        score, info = score_model(tft, df, val_df, CONFIG["objective"])

    for k, v in info.items():
        trial.set_user_attr(k, None if v is None else float(v))
    print(f"[Trial {trial.number}] {CONFIG['objective']} = {score:.2f}  "
          f"(hypoxia AP {info.get('val_hypoxia_average_precision', float('nan')):.2f}, "
          f"hypoxic-week MAE {info.get('val_hypoxic_week_mae', float('nan')):.1f}, "
          f"recall {info.get('val_hypoxia_recall_week', float('nan')):.2f} / precision "
          f"{info.get('val_hypoxia_precision_week', float('nan')):.2f}; "
          f"val MAE {info.get('val_mae', float('nan')):.1f}, climatology "
          f"{info.get('climatology_mae') or float('nan'):.1f}, PICP {info.get('val_picp', float('nan')):.2f})")
    return score


def main():
    parser = argparse.ArgumentParser(description="Tune TFT hyperparameters with Optuna")
    parser.add_argument("--n-trials", type=int, default=50, help="Number of Optuna trials")
    parser.add_argument("--output", type=str, default="tuned_hyperparameters.json",
                        help="Output JSON file for best hyperparameters")
    parser.add_argument("--study-name", type=str, default="hypoxia_tft_tuning_v2",
                        help="Optuna study name")
    parser.add_argument("--storage", type=str, default=None,
                        help="Optuna storage URL (e.g., sqlite:///optuna.db)")
    parser.add_argument("--no-reanalysis", action="store_true",
                        help="Disable Copernicus reanalysis gap-filling")
    parser.add_argument("--start-date", type=str, default=prepare.MODEL_START_DATE,
                        help="Drop rows before this date")
    parser.add_argument("--filled-target-weight", type=float, default=None,
                        help="Loss weight multiplier for interpolated/reanalysis O2 targets")
    parser.add_argument("--decoder-length", type=int, default=4,
                        help="Forecast horizon in weeks (fixed, not tuned)")
    parser.add_argument("--max-epochs", type=int, default=30, help="Max epochs per trial")
    parser.add_argument("--objective", choices=["hypoxia", "mae", "tier_mae"], default="hypoxia",
                        help="hypoxia (default): hypoxic-week error + 100 x (1 - average precision) "
                             "of hypoxia detection, one forecast per measured week; "
                             "mae: validation MAE on real observations, all horizons; "
                             "tier_mae: mean of per-tier MAEs (favours the hypoxic tail)")
    args = parser.parse_args()

    CONFIG.update(
        use_reanalysis=not args.no_reanalysis,
        start_date=args.start_date,
        filled_target_weight=args.filled_target_weight,
        decoder_length=args.decoder_length,
        objective=args.objective,
        max_epochs=args.max_epochs,
    )

    # Disable deterministic algorithms for CUDA compatibility
    # Some CUDA operations (like upsample_linear1d_backward) don't have deterministic implementations
    import torch
    torch.use_deterministic_algorithms(False)
    # Disable cuDNN deterministic mode to allow non-deterministic operations
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

    # Create Optuna study with TPE sampler (same as reference paper)
    sampler = TPESampler(seed=42)  # Reproducibility
    study = optuna.create_study(
        study_name=args.study_name,
        direction="minimize",
        sampler=sampler,
        storage=args.storage,
        load_if_exists=True,
    )

    print(f"Starting hyperparameter tuning with {args.n_trials} trials...")
    print(f"Study name: {args.study_name}")
    if args.storage:
        print(f"Storage: {args.storage}")

    # Run optimization
    study.optimize(objective, n_trials=args.n_trials, show_progress_bar=True)

    # Print results
    print("\n" + "="*80)
    print("Hyperparameter Tuning Complete!")
    print("="*80)
    print(f"\nBest trial: {study.best_trial.number}")
    print(f"Best validation {args.objective}: {study.best_value:.4f}")
    for k, v in study.best_trial.user_attrs.items():
        print(f"  {k}: {v}")
    print("\nBest hyperparameters:")
    for key, value in study.best_params.items():
        print(f"  {key}: {value}")

    # Save best hyperparameters to JSON
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    best_config = {
        "hyperparameters": {**study.best_params, "decoder_length": args.decoder_length},
        "objective": args.objective,
        "objective_value": study.best_value,
        "validation_metrics": study.best_trial.user_attrs,
        "trial_number": study.best_trial.number,
    }

    with open(output_path, "w") as f:
        json.dump(best_config, f, indent=2)

    print(f"\nBest hyperparameters saved to: {output_path}")

    # Print summary statistics
    print(f"\nTuning summary:")
    print(f"  Total trials: {len(study.trials)}")
    print(f"  Completed trials: {len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])}")
    print(f"  Pruned trials: {len([t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED])}")
    print(f"  Failed trials: {len([t for t in study.trials if t.state == optuna.trial.TrialState.FAIL])}")


if __name__ == "__main__":
    main()
