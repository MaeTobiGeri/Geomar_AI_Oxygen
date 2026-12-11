"""Generate full dataset predictions for visualization and honest evaluation.

Every forecast window is predicted in one batched call (src/forecast_eval.py), for all
horizons (1-4 weeks ahead), with each forecast stored under the week it actually
predicts. Metrics are computed on REAL O2 observations only and always reported next
to two baselines (last real measurement, seasonal climatology).

Outputs (in --output-dir):
  predictions.csv                 horizon-1 forecasts (Date, Actual, P10, P50, P90, Split, ...)
  predictions_all_horizons.csv    every (target week, horizon) forecast + baselines
  metrics.json                    {"scope", "alarm_threshold", "overall", "by_horizon",
                                  "hypoxia_week_level", "by_measurement_age"}
  metrics_validation.json         validation part of metrics.json (kept for old readers)
  full_dataset_predictions*.png/html, residuals.png, horizon_mae.png, stratified_*.png
  hypoxia_detection.png           hypoxia detection, one forecast per measured week

Gaps in the data (rows dropped because of missing values) are NOT drawn as
empty stretches. The x-axis is "compressed": every row gets the next free
position, so the segments sit directly next to each other. A thin dotted line
marks every place where time was skipped. Training and validation rows are
shaded in different colours.

Usage:
    python generate_full_predictions.py [--checkpoint-path PATH] [--output-dir DIR]
"""

import argparse
import json
import sys
from pathlib import Path
from datetime import datetime
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from src import prepare, dataset, visualization, metrics, forecast_eval


try:
    from pytorch_forecasting.data.encoders import GroupNormalizer, NaNLabelEncoder
    from pytorch_forecasting.metrics import QuantileLoss
    from pytorch_forecasting.data.timeseries import TimeSeriesDataSet

    safe_classes = [
        GroupNormalizer, NaNLabelEncoder, QuantileLoss, TimeSeriesDataSet,
        pd.DataFrame, pd.Series, pd.Index, pd.RangeIndex, pd.DatetimeIndex
    ]
    torch.serialization.add_safe_globals(safe_classes)
except (ImportError, AttributeError):
    pass


SPLIT_COLORS = {"training": "tab:blue", "validation": "tab:orange"}
PLOTLY_SPLIT_COLORS = {"training": "#1f77b4", "validation": "#ff7f0e"}


def find_gap_positions(dates: pd.Series, gap_threshold_days: int) -> list:
    """Row positions that are the FIRST row after a time gap larger than the threshold."""
    d = pd.to_datetime(dates).reset_index(drop=True)
    diffs = d.diff().dt.days
    return diffs.index[diffs > gap_threshold_days].tolist()


def split_spans(split: pd.Series) -> list:
    """Contiguous runs of the same split label -> list of (start_pos, end_pos, label)."""
    labels = split.to_numpy()
    spans, start = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            spans.append((start, i - 1, labels[start]))
            start = i
    return spans


def date_ticks(dates: pd.Series, n_ticks: int = 14):
    """Evenly spaced row positions with their real dates as labels."""
    d = pd.to_datetime(dates).reset_index(drop=True)
    pos = np.unique(np.linspace(0, len(d) - 1, min(n_ticks, len(d))).astype(int))
    return pos, [d.iloc[p].strftime("%Y-%m") for p in pos]


def decorate_axis(ax, df: pd.DataFrame, gap_positions: list):
    """Add split shading, gap markers and date tick labels to a matplotlib axis."""
    used = set()
    for start, end, label in split_spans(df["Split"]):
        ax.axvspan(
            start - 0.5, end + 0.5,
            color=SPLIT_COLORS.get(label, "gray"), alpha=0.10,
            label=None if label in used else f"{label} data",
        )
        used.add(label)

    for k, pos in enumerate(gap_positions):
        ax.axvline(
            pos - 0.5, color="gray", linestyle=":", linewidth=0.9,
            label="time gap (skipped)" if k == 0 else None,
        )

    ticks, labels = date_ticks(df["Date"])
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_xlim(-0.5, len(df) - 0.5)
    ax.set_xlabel("Date (compressed axis: gaps removed, dotted lines mark skipped time)")


def _actual_line(df):
    """Curve to draw for the actual O2: the interpolated series when available (display
    only; the model never sees it), else the target column."""
    return df["Actual_interp"].fillna(df["Actual"]) if "Actual_interp" in df.columns else df["Actual"]


def plot_compressed_predictions(df, gap_positions, title, figsize=(20, 6)):
    x = np.arange(len(df))
    obs = (df["Observed"] == 1).to_numpy() if "Observed" in df.columns else np.ones(len(df), bool)
    fig, ax = plt.subplots(figsize=figsize)
    decorate_axis(ax, df, gap_positions)

    ax.fill_between(x, df["P10"], df["P90"], color="tab:red", alpha=0.25, label="P10-P90 interval")
    ax.plot(x, df["P50"], color="tab:red", linewidth=1.2, label="Prediction (P50)")
    ax.plot(x, _actual_line(df), color="gray", linewidth=0.8, alpha=0.8,
            label="Actual (interpolated between measurements, display only)")
    ax.scatter(x[obs], df["Actual"].to_numpy()[obs], s=10, color="black", zorder=3,
               label="Real measurement (scored)")

    ax.set_ylabel("Oxygen [µmol/l]")
    ax.set_title(title)
    ax.legend(loc="upper right", ncol=3)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_compressed_residuals(df, gap_positions, figsize=(20, 4)):
    x = np.arange(len(df))
    obs = (df["Observed"] == 1).to_numpy() if "Observed" in df.columns else np.ones(len(df), bool)
    residuals = (_actual_line(df) - df["P50"]).to_numpy()
    fig, ax = plt.subplots(figsize=figsize)
    decorate_axis(ax, df, gap_positions)

    ax.axhline(0, color="black", linewidth=0.8)
    ax.plot(x, residuals, color="tab:purple", linewidth=0.6, alpha=0.4,
            label="Residual vs interpolated actual")
    ax.scatter(x[obs], residuals[obs], s=10, color="tab:purple", zorder=3,
               label="Residual at real measurement (actual - P50)")
    ax.set_ylabel("Residual [µmol/l]")
    ax.set_title("Prediction residuals (horizon 1)")
    ax.legend(loc="upper right", ncol=3)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_horizon_mae(results, figsize=(10, 5)):
    """MAE per forecast horizon: model vs both baselines, per split."""
    splits = list(results["by_horizon"].keys())
    fig, axes = plt.subplots(1, len(splits), figsize=figsize, sharey=True, squeeze=False)
    for ax, split in zip(axes[0], splits):
        hs = sorted(results["by_horizon"][split], key=int)
        blocks = [results["by_horizon"][split][h] for h in hs]
        ax.plot(hs, [b["model"]["mae"] for b in blocks], "o-", color="tab:red", label="Model (P50)")
        for name, style in (("persistence", "s--"), ("climatology", "^--")):
            ax.plot(hs, [b["baselines"].get(name, {}).get("mae", np.nan) for b in blocks],
                    style, color="gray" if name == "persistence" else "tab:blue",
                    label=f"Baseline: {name}")
        ax.set_title(f"{split} (real observations only)")
        ax.set_xlabel("Forecast horizon [weeks ahead]")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("MAE [µmol/l]")
    axes[0][-1].legend()
    fig.tight_layout()
    return fig


def plot_hypoxia_detection(weeks: pd.DataFrame, stats: dict, title: str, figsize=(20, 6)):
    """Hypoxia detection for the measured weeks of one split.

    One forecast per measured week (the most recently issued): P10-P90 range, median,
    the measurement, and the hypoxia line. A hypoxic week the median forecast misses
    (P50 >= 60 although O2 < 60) is marked with a red ring - the failure an alert
    system must avoid."""
    x = np.arange(len(weeks))
    actual = weeks["Actual"].to_numpy(float)
    hypoxic = actual < metrics.HYPOXIA_THRESHOLD
    missed = hypoxic & ~(weeks["P50"].to_numpy(float) < metrics.HYPOXIA_THRESHOLD)
    false_alarm = ~hypoxic & (weeks["P50"].to_numpy(float) < metrics.HYPOXIA_THRESHOLD)

    fig, ax = plt.subplots(figsize=figsize)
    ax.axhspan(-5, metrics.HYPOXIA_THRESHOLD, color="tab:red", alpha=0.06)
    ax.axhline(metrics.HYPOXIA_THRESHOLD, color="tab:red", linestyle="--", linewidth=1,
               label=f"hypoxia line ({metrics.HYPOXIA_THRESHOLD:g} µmol/l)")
    ax.vlines(x, weeks["P10"], weeks["P90"], color="tab:orange", alpha=0.35, linewidth=5,
              label="forecast P10-P90")
    ax.plot(x, weeks["P50"], "o-", color="tab:orange", linewidth=1, markersize=3,
            label="forecast P50 (median)")
    ax.scatter(x[~hypoxic], actual[~hypoxic], s=28, color="black", zorder=4,
               label="measured O2")
    ax.scatter(x[hypoxic], actual[hypoxic], s=45, color="tab:red", zorder=5,
               label="measured O2 - hypoxic week")
    if missed.any():
        ax.scatter(x[missed], actual[missed], s=220, facecolors="none", edgecolors="red",
                   linewidths=2, zorder=6, label="MISSED hypoxic week (forecast >= 60)")
    if false_alarm.any():
        ax.scatter(x[false_alarm], actual[false_alarm], s=120, facecolors="none",
                   edgecolors="tab:blue", linewidths=1.5, zorder=6,
                   label="false alarm (forecast < 60)")

    ticks, labels = date_ticks(weeks["Date"])
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_xlim(-1, len(weeks))
    ax.set_ylim(bottom=max(-5, float(np.nanmin(weeks["P10"])) - 10))
    ax.set_ylabel("Oxygen [µmol/l]")
    r = stats["rules"]
    ap = stats["average_precision"].get("model")
    ax.set_title(
        f"{title}: {len(weeks)} measured weeks, {int(hypoxic.sum())} hypoxic - "
        f"found by forecast < 60: {int(hypoxic.sum()) - int(missed.sum())} of {int(hypoxic.sum())} "
        f"(recall {r['model P50<60']['recall']:.2f}, precision {r['model P50<60']['precision']:.2f}), "
        f"average precision {ap:.2f}, error on hypoxic weeks "
        f"{stats['hypoxic_week_mae']['model']:.0f} µmol/l"
    )
    ax.legend(loc="upper right", ncol=3)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_compressed_predictions_interactive(df, gap_positions, title):
    import plotly.graph_objects as go

    x = np.arange(len(df))
    dates = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d").to_numpy()
    split = df["Split"].to_numpy()
    custom = np.stack([dates, split], axis=-1)
    hover = "%{customdata[0]} (%{customdata[1]})<br>%{y:.1f} µmol/l<extra>%{fullData.name}</extra>"
    obs = (df["Observed"] == 1).to_numpy() if "Observed" in df.columns else np.ones(len(df), bool)

    fig = go.Figure()

    for start, end, label in split_spans(df["Split"]):
        fig.add_vrect(
            x0=start - 0.5, x1=end + 0.5,
            fillcolor=PLOTLY_SPLIT_COLORS.get(label, "gray"), opacity=0.10,
            layer="below", line_width=0,
            annotation_text=f"{label} data", annotation_position="top left",
        )

    for pos in gap_positions:
        fig.add_vline(x=pos - 0.5, line_dash="dot", line_color="gray", line_width=1)

    fig.add_trace(go.Scatter(x=x, y=df["P90"], mode="lines", line=dict(width=0),
                             showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=df["P10"], mode="lines", line=dict(width=0),
                             fill="tonexty", fillcolor="rgba(214,39,40,0.25)",
                             name="P10-P90 interval", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=df["P50"], mode="lines", line=dict(color="crimson", width=1.5),
                             name="Prediction (P50)", customdata=custom, hovertemplate=hover))
    fig.add_trace(go.Scatter(x=x, y=_actual_line(df), mode="lines", line=dict(color="gray", width=1),
                             name="Actual (interpolated, display only)", customdata=custom, hovertemplate=hover))
    fig.add_trace(go.Scatter(x=x[obs], y=df["Actual"].to_numpy()[obs], mode="markers",
                             marker=dict(color="black", size=5), name="Real measurement",
                             customdata=custom[obs], hovertemplate=hover))

    ticks, labels = date_ticks(df["Date"])
    fig.update_layout(
        title=title,
        xaxis=dict(tickmode="array", tickvals=ticks, ticktext=labels, tickangle=-45,
                   title="Date (compressed axis: dotted lines mark skipped time)"),
        yaxis_title="Oxygen [µmol/l]",
        hovermode="x unified",
        template="plotly_white",
    )
    return fig


def convert_to_native(obj):
    """Recursively convert numpy types to native Python types for JSON."""
    if isinstance(obj, dict):
        return {k: convert_to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [convert_to_native(item) for item in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, float) and np.isnan(obj):
        return None
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def main():
    parser = argparse.ArgumentParser(description="Generate full dataset predictions")

    parser.add_argument("--checkpoint-path", type=str, default="models/hypoxia_tft/best_model.ckpt",
                        help="Path to model checkpoint")
    parser.add_argument("--output-dir", type=str, default="outputs/full_predictions",
                        help="Directory to save results")
    # Kept for backwards compatibility with older notebook cells. Encoder/decoder lengths
    # and features are now read from the checkpoint, so these are ignored.
    parser.add_argument("--encoder-length", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--decoder-length", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--train-split-ratio", type=float, default=0.8,
                        help="Train/val split ratio (must match training)")
    parser.add_argument("--start-date", type=str, default=prepare.MODEL_START_DATE,
                        help="Drop rows before this date (must match training)")
    parser.add_argument("--no-reanalysis", action="store_true",
                        help="Disable Copernicus reanalysis gap-filling (must match training)")
    parser.add_argument("--gap-threshold-days", type=int, default=14,
                        help="Time jump (days) between consecutive rows that counts as a gap")
    parser.add_argument("--plot-horizons", type=int, nargs="+", default=[1, 4],
                        help="Horizons to draw full-dataset plots for (1 = one week ahead)")

    args = parser.parse_args()

    print("="*80)
    print("FULL DATASET PREDICTION GENERATION")
    print("="*80)
    print(f"\nCheckpoint: {args.checkpoint_path}")
    print(f"Output directory: {args.output_dir}")

    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print("\nLoading and preparing data...")
    df_labeled = prepare.build_model_frame(
        use_reanalysis=not args.no_reanalysis, start_date=args.start_date
    )

    train_df, val_df = dataset.split_train_validation(
        df_labeled, train_ratio=args.train_split_ratio
    )
    val_start = pd.to_datetime(val_df["Date"]).min()
    print(f"  Training rows: {len(train_df)} ({train_df['Date'].min()} to {train_df['Date'].max()})")
    print(f"  Validation rows: {len(val_df)} ({val_df['Date'].min()} to {val_df['Date'].max()})")

    print(f"\nLoading model from {args.checkpoint_path}...")
    try:
        tft_model = forecast_eval.load_model(args.checkpoint_path)
        print("  Model loaded successfully")
    except Exception as e:
        print(f"  ERROR: Failed to load model: {e}")
        sys.exit(1)

    print("\nPredicting all forecast windows (one batched call)...")
    forecasts = forecast_eval.predict_windows(tft_model, df_labeled)
    if forecasts.empty:
        print("ERROR: no predictions were generated.")
        sys.exit(1)
    table = forecast_eval.attach_truth_and_baselines(forecasts, df_labeled, val_start)
    print(f"  {len(table)} forecasts, horizons {sorted(table['Horizon'].unique().tolist())}")

    all_path = output_path / "predictions_all_horizons.csv"
    table.to_csv(all_path, index=False)
    print(f"  Saved: {all_path}")

    h1 = table[table["Horizon"] == 1].sort_values("Date").reset_index(drop=True)
    predictions_path = output_path / "predictions.csv"
    h1[[c for c in ["Date", "Actual", "Actual_interp", "P10", "P50", "P90", "Split", "Observed",
                    "Last_Obs_Date", "Weeks_since_last_measurement",
                    "Baseline_persistence", "Baseline_climatology"] if c in h1.columns]
       ].to_csv(predictions_path, index=False)
    print(f"  Saved: {predictions_path} (horizon 1)")

    print("\nCalculating metrics (real O2 observations only)...")
    results = metrics.evaluate_forecast_table(table)
    metrics.print_forecast_report(results)

    with open(output_path / "metrics.json", "w") as f:
        json.dump(convert_to_native(results), f, indent=2)
    if "validation" in results["overall"]:
        val_only = {
            "scope": results["scope"],
            "alarm_threshold": results["alarm_threshold"],
            **results["overall"]["validation"],
            "by_horizon": results["by_horizon"]["validation"],
            "hypoxia_week_level": {
                **results["hypoxia_week_level"],
                "by_split": {"validation": results["hypoxia_week_level"]["by_split"]["validation"]},
            },
            "by_measurement_age": {"validation": results["by_measurement_age"].get("validation", {})},
        }
        with open(output_path / "metrics_validation.json", "w") as f:
            json.dump(convert_to_native(val_only), f, indent=2)
    print(f"\nMetrics saved to: {output_path / 'metrics.json'}")

    print("\nGenerating visualizations...")
    for h in args.plot_horizons:
        hdf = table[table["Horizon"] == h].sort_values("Date").reset_index(drop=True)
        if hdf.empty:
            continue
        gaps = find_gap_positions(hdf["Date"], args.gap_threshold_days)
        suffix = "" if h == 1 else f"_h{h}"
        fig = plot_compressed_predictions(
            hdf, gaps,
            title=f"Model Predictions vs Actual Oxygen - {h} week(s) ahead (gaps removed)",
        )
        fig.savefig(output_path / f"full_dataset_predictions{suffix}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: full_dataset_predictions{suffix}.png")

    gap_positions = find_gap_positions(h1["Date"], args.gap_threshold_days)
    fig2 = plot_compressed_predictions_interactive(
        h1, gap_positions,
        title="Model Predictions vs Actual Oxygen - 1 week ahead (interactive, gaps removed)",
    )
    fig2.write_html(output_path / "full_dataset_predictions_interactive.html")
    print("  Saved: full_dataset_predictions_interactive.html")

    fig3 = plot_compressed_residuals(h1, gap_positions, figsize=(20, 4))
    fig3.savefig(output_path / "residuals.png", dpi=200, bbox_inches="tight")
    plt.close(fig3)
    print("  Saved: residuals.png")

    fig4 = plot_horizon_mae(results)
    fig4.savefig(output_path / "horizon_mae.png", dpi=200, bbox_inches="tight")
    plt.close(fig4)
    print("  Saved: horizon_mae.png")

    if "validation" in results["overall"]:
        strat = results["overall"]["validation"]["stratified"]
        for metric_name, label in (("mae", "MAE"), ("picp", "PICP")):
            fig = visualization.plot_stratified_performance(
                strat, metric_name=metric_name,
                title=f"{label} by Hypoxia Tier (validation, real observations, all horizons)",
            )
            fig.savefig(output_path / f"stratified_{metric_name}.png", dpi=200, bbox_inches="tight")
            plt.close(fig)
            print(f"  Saved: stratified_{metric_name}.png")

    # Hypoxia detection, one forecast per measured week - the chart for the question
    # "does the forecast show every hypoxic week?"
    measured = metrics.freshest_forecasts(table[table["Observed"] == 1]).sort_values("Date")
    for split, stats in results["hypoxia_week_level"]["by_split"].items():
        part = measured[measured["Split"] == split].reset_index(drop=True)
        fig = plot_hypoxia_detection(part, stats, f"Hypoxia detection - {split} data")
        fig.savefig(output_path / f"hypoxia_detection_{split}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: hypoxia_detection_{split}.png")

    def _summary_block(b):
        return {
            "n": b["n"],
            "mae": b["model"]["mae"], "rmse": b["model"]["rmse"], "bias": b["model"]["bias"],
            "picp": b["picp_p10_p90"],
            "persistence_mae": b["baselines"].get("persistence", {}).get("mae"),
            "climatology_mae": b["baselines"].get("climatology", {}).get("mae"),
            "skill_vs_persistence_mae": b.get("skill_vs_persistence_mae"),
        }

    def _hypoxia_block(d):
        r = d["rules"]
        return {
            "measured_weeks": d["n_weeks"],
            "hypoxic_weeks": d["n_hypoxic_weeks"],
            "forecast_below_60": {"recall": r["model P50<60"]["recall"],
                                  "precision": r["model P50<60"]["precision"],
                                  "missed_weeks": r["model P50<60"]["missed_weeks"]},
            "forecast_low_bound_below_60": {"recall": r["model P10<60"]["recall"],
                                            "precision": r["model P10<60"]["precision"],
                                            "missed_weeks": r["model P10<60"]["missed_weeks"]},
            "average_precision": d["average_precision"],
            "error_on_hypoxic_weeks": d["hypoxic_week_mae"],
        }

    summary = {
        "generated_at": datetime.now().isoformat(),
        "checkpoint_path": args.checkpoint_path,
        "scope": results["scope"],
        "num_forecasts": int(len(table)),
        "num_scored": int((table["Observed"] == 1).sum()),
        "date_range": {"start": str(table["Date"].min()), "end": str(table["Date"].max())},
        "split": {
            "train_split_ratio": args.train_split_ratio,
            "validation_start": str(val_start),
            "training_rows": int(len(train_df)),
            "validation_rows": int(len(val_df)),
        },
        "metrics_summary": {split: _summary_block(b) for split, b in results["overall"].items()},
        "hypoxia_detection": {split: _hypoxia_block(d)
                              for split, d in results["hypoxia_week_level"]["by_split"].items()},
    }
    with open(output_path / "summary.json", "w") as f:
        json.dump(convert_to_native(summary), f, indent=2)

    print("\n" + "="*80)
    print("GENERATION COMPLETE")
    print("="*80)
    print(f"\nAll outputs saved to: {output_path}")


if __name__ == "__main__":
    main()
