"""Uncertainty quantification and evaluation metrics for hypoxia prediction.

Implements metrics from reference paper (AE-DeepAR) including:
- PICP (Prediction Interval Coverage Probability)
- MAE, MSE, RMSE, MAPE
- Stratified metrics by hypoxia tier
- Calibration curves for uncertainty assessment

Based on BUILD_PLAN.md Phase 9 and reference model comparison.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from sklearn.metrics import mean_squared_error


# Tier boundaries come from labeling.THRESHOLDS so evaluation tiers match the tiers used
# for the loss weights (previously 62.5/93.75/125 here vs 30/60/80 in labeling).
from src.labeling import THRESHOLDS as _LABEL_THRESHOLDS

TIER_BOUNDS = {
    "severe (<30)": (-np.inf, _LABEL_THRESHOLDS["severe"]),
    "hypoxic (30-60)": (_LABEL_THRESHOLDS["severe"], _LABEL_THRESHOLDS["hypoxic"]),
    "watch (60-80)": (_LABEL_THRESHOLDS["hypoxic"], _LABEL_THRESHOLDS["watch"]),
    "normoxic (>=80)": (_LABEL_THRESHOLDS["watch"], np.inf),
}
HYPOXIA_THRESHOLD = _LABEL_THRESHOLDS["hypoxic"]


def calculate_picp(
    y_true: np.ndarray,
    y_lower: np.ndarray,
    y_upper: np.ndarray,
    confidence_level: float = 0.90
) -> float:
    """Calculate Prediction Interval Coverage Probability (PICP).

    PICP measures how often the true value falls within the predicted interval.
    A well-calibrated model at 90% confidence should have PICP ≈ 0.90.

    Args:
        y_true: True values
        y_lower: Lower bound of prediction interval (e.g., P10)
        y_upper: Upper bound of prediction interval (e.g., P90)
        confidence_level: Expected coverage probability (default: 0.90 for P10-P90)

    Returns:
        PICP score (0 to 1, higher is better)
    """
    # Check which predictions cover the true value
    covered = (y_true >= y_lower) & (y_true <= y_upper)

    # Calculate coverage percentage
    picp = covered.mean()

    return picp


def calculate_mpiw(
    y_lower: np.ndarray,
    y_upper: np.ndarray,
    y_true_range: Optional[float] = None
) -> float:
    """Calculate Mean Prediction Interval Width (MPIW).

    MPIW measures the average width of prediction intervals.
    Narrower intervals are better (more precise predictions).

    Args:
        y_lower: Lower bound of prediction interval
        y_upper: Upper bound of prediction interval
        y_true_range: Range of true values for normalization (optional)

    Returns:
        MPIW score (lower is better)
    """
    widths = y_upper - y_lower
    mpiw = widths.mean()

    # Normalize by target range if provided
    if y_true_range is not None:
        mpiw = mpiw / y_true_range

    return mpiw


def calculate_calibration_curve(
    y_true: np.ndarray,
    predictions: np.ndarray,
    n_bins: int = 10
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculate calibration curve for predicted quantiles.

    For a well-calibrated model, predicted quantiles should match empirical quantiles.

    Args:
        y_true: True values
        predictions: Predicted quantile values (e.g., P50)
        n_bins: Number of bins for calibration curve

    Returns:
        Tuple of (bin_centers, empirical_coverage, predicted_coverage)
    """
    # Sort by predictions
    sorted_indices = np.argsort(predictions)
    sorted_true = y_true[sorted_indices]
    sorted_pred = predictions[sorted_indices]

    # Create bins
    bin_edges = np.linspace(0, len(predictions), n_bins + 1, dtype=int)

    bin_centers = []
    empirical_coverage = []
    predicted_coverage = []

    for i in range(n_bins):
        start_idx = bin_edges[i]
        end_idx = bin_edges[i + 1]

        if start_idx >= end_idx:
            continue

        bin_true = sorted_true[start_idx:end_idx]
        bin_pred = sorted_pred[start_idx:end_idx]

        # Empirical: how many true values are below bin mean
        bin_center = (start_idx + end_idx) / 2 / len(predictions)
        bin_centers.append(bin_center)

        # Predicted coverage (average predicted value in bin)
        predicted_coverage.append(bin_pred.mean())

        # Empirical coverage (fraction of true values below this bin)
        empirical_coverage.append(bin_true.mean())

    return (
        np.array(bin_centers),
        np.array(empirical_coverage),
        np.array(predicted_coverage)
    )


def calculate_standard_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> Dict[str, float]:
    """Calculate standard regression metrics (MAE, MSE, RMSE, sMAPE, bias).

    Args:
        y_true: True values
        y_pred: Predicted values (typically P50/median)

    Returns:
        Dictionary of metric scores
    """
    # Remove NaN values
    valid_mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true = y_true[valid_mask]
    y_pred = y_pred[valid_mask]

    if len(y_true) == 0:
        return {
            'mae': np.nan,
            'mse': np.nan,
            'rmse': np.nan,
            'smape': np.nan,
            'bias': np.nan,
            'n_samples': 0
        }

    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    mse = float(np.mean(err ** 2))
    rmse = float(np.sqrt(mse))

    # sMAPE instead of MAPE: O2 regularly hits 0 at 25 m, which made MAPE explode (~1e8 %).
    denom = np.abs(y_true) + np.abs(y_pred)
    smape = float(np.mean(np.where(denom > 0, 2 * np.abs(err) / np.where(denom > 0, denom, 1), 0.0)) * 100)

    return {
        'mae': mae,
        'mse': mse,
        'rmse': rmse,
        'smape': smape,
        'bias': float(np.mean(y_true - y_pred)),  # >0: model predicts too LOW
        'n_samples': int(len(y_true))
    }


def stratified_metrics_by_tier(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_lower: Optional[np.ndarray] = None,
    y_upper: Optional[np.ndarray] = None
) -> Dict[str, Dict]:
    """Calculate metrics stratified by hypoxia tier.

    Important for assessing model performance on extreme hypoxia events.

    Args:
        y_true: True oxygen values
        y_pred: Predicted values (P50)
        y_lower: Lower prediction bound (P10), optional
        y_upper: Upper prediction bound (P90), optional

    Returns:
        Dictionary mapping tier names to metric dictionaries
    """
    results = {}

    tiers = {name: (y_true >= lo) & (y_true < hi) for name, (lo, hi) in TIER_BOUNDS.items()}

    for tier_name, tier_mask in tiers.items():
        if tier_mask.sum() == 0:
            results[tier_name] = {
                'n_samples': 0,
                'mae': np.nan,
                'rmse': np.nan,
                'picp': np.nan
            }
            continue

        # Standard metrics for this tier
        tier_metrics = calculate_standard_metrics(
            y_true[tier_mask],
            y_pred[tier_mask]
        )

        # PICP for this tier (if bounds provided)
        if y_lower is not None and y_upper is not None:
            picp = calculate_picp(
                y_true[tier_mask],
                y_lower[tier_mask],
                y_upper[tier_mask]
            )
            tier_metrics['picp'] = picp

        results[tier_name] = tier_metrics

    return results


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred_p10: np.ndarray,
    y_pred_p50: np.ndarray,
    y_pred_p90: np.ndarray,
    confidence_levels: List[float] = [0.80, 0.90, 0.95]
) -> Dict:
    """Comprehensive evaluation of probabilistic predictions.

    Args:
        y_true: True oxygen values
        y_pred_p10: 10th percentile predictions
        y_pred_p50: 50th percentile (median) predictions
        y_pred_p90: 90th percentile predictions
        confidence_levels: Confidence levels to evaluate (default: [0.80, 0.90, 0.95])

    Returns:
        Dictionary with comprehensive metrics
    """
    results = {}

    # Standard metrics (on median prediction)
    results['standard_metrics'] = calculate_standard_metrics(y_true, y_pred_p50)

    # PICP at P10-P90 interval (80% confidence)
    results['picp_p10_p90'] = calculate_picp(y_true, y_pred_p10, y_pred_p90, confidence_level=0.80)

    # MPIW (prediction interval width)
    y_range = y_true.max() - y_true.min()
    results['mpiw'] = calculate_mpiw(y_pred_p10, y_pred_p90, y_true_range=y_range)
    results['mpiw_raw'] = calculate_mpiw(y_pred_p10, y_pred_p90)

    # Stratified metrics by hypoxia tier
    results['stratified'] = stratified_metrics_by_tier(
        y_true,
        y_pred_p50,
        y_pred_p10,
        y_pred_p90
    )

    # Calibration assessment
    calibration = calculate_calibration_curve(y_true, y_pred_p50, n_bins=10)
    results['calibration'] = {
        'bin_centers': calibration[0].tolist(),
        'empirical_coverage': calibration[1].tolist(),
        'predicted_coverage': calibration[2].tolist()
    }

    return results


def print_evaluation_report(results: Dict):
    """Print formatted evaluation report.

    Args:
        results: Results dictionary from evaluate_predictions()
    """
    print("\n" + "="*80)
    print("UNCERTAINTY QUANTIFICATION METRICS")
    print("="*80)

    # Standard metrics
    std_metrics = results['standard_metrics']
    print("\nStandard Metrics (on P50 predictions):")
    print(f"  MAE:         {std_metrics['mae']:.2f} µmol/L")
    print(f"  RMSE:        {std_metrics['rmse']:.2f} µmol/L")
    print(f"  sMAPE:       {std_metrics['smape']:.2f}%")
    print(f"  Bias:        {std_metrics['bias']:+.2f} µmol/L (actual - P50)")
    print(f"  N samples:   {std_metrics['n_samples']}")

    # Uncertainty metrics
    print("\nUncertainty Metrics:")
    print(f"  PICP (P10-P90): {results['picp_p10_p90']:.2%} (target: ~80%)")
    print(f"  MPIW (normalized): {results['mpiw']:.2%}")
    print(f"  MPIW (raw):        {results['mpiw_raw']:.2f} µmol/L")

    # Calibration assessment
    picp_diff = abs(results['picp_p10_p90'] - 0.80)
    if picp_diff < 0.05:
        calibration_status = "Well calibrated ✓"
    elif picp_diff < 0.10:
        calibration_status = "Moderately calibrated"
    else:
        calibration_status = "Poorly calibrated ✗"
    print(f"  Calibration: {calibration_status}")

    # Stratified metrics
    print("\nStratified Metrics by Hypoxia Tier:")
    print(f"  {'Tier':<20} {'N':<8} {'MAE':<12} {'RMSE':<12} {'PICP':<12}")
    print(f"  {'-'*20} {'-'*8} {'-'*12} {'-'*12} {'-'*12}")

    for tier_name, tier_metrics in results['stratified'].items():
        n = tier_metrics['n_samples']
        mae = tier_metrics.get('mae', np.nan)
        rmse = tier_metrics.get('rmse', np.nan)
        picp = tier_metrics.get('picp', np.nan)

        tier_display = tier_name.replace('_', ' ').title()

        if n > 0:
            print(f"  {tier_display:<20} {n:<8} {mae:<12.2f} {rmse:<12.2f} {picp:<12.2%}")
        else:
            print(f"  {tier_display:<20} {n:<8} {'N/A':<12} {'N/A':<12} {'N/A':<12}")

    print("\n" + "="*80)


def calculate_prediction_skill(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    baseline_pred: Optional[np.ndarray] = None
) -> float:
    """Calculate prediction skill score relative to baseline.

    Skill score = 1 - (MSE_model / MSE_baseline)
    Positive values indicate improvement over baseline.

    Args:
        y_true: True values
        y_pred: Model predictions
        baseline_pred: Baseline predictions (if None, use climatology/mean)

    Returns:
        Skill score (higher is better, 0 = same as baseline, 1 = perfect)
    """
    # If no baseline provided, use climatology (mean)
    if baseline_pred is None:
        baseline_pred = np.full_like(y_true, y_true.mean())

    # Calculate MSE for both
    mse_model = mean_squared_error(y_true, y_pred)
    mse_baseline = mean_squared_error(y_true, baseline_pred)

    # Calculate skill
    if mse_baseline == 0:
        return np.nan

    skill = 1 - (mse_model / mse_baseline)

    return skill


# ---------------------------------------------------------------------------
# Forecast-table evaluation (src/forecast_eval.py output)
# ---------------------------------------------------------------------------

def detection_scores(y_true: np.ndarray, alarm: np.ndarray, threshold: float = HYPOXIA_THRESHOLD) -> Dict:
    """Precision / recall / F1 of a boolean hypoxia alarm against y_true < threshold."""
    event = y_true < threshold
    tp = int((event & alarm).sum())
    fp = int((~event & alarm).sum())
    fn = int((event & ~alarm).sum())
    precision = tp / (tp + fp) if tp + fp else np.nan
    recall = tp / (tp + fn) if tp + fn else np.nan
    f1 = (2 * precision * recall / (precision + recall)
          if tp and not np.isnan(precision + recall) else 0.0)
    return {"precision": precision, "recall": recall, "f1": f1,
            "n_events": int(event.sum()), "n_alarms": int(alarm.sum())}


def average_precision(y_true: np.ndarray, score: np.ndarray,
                      threshold: float = HYPOXIA_THRESHOLD) -> float:
    """Precision-recall area (average precision) for the event `y_true < threshold`.

    Unlike precision / recall at one cut-off this uses the whole ranking: weeks scored
    by `score` (higher = more likely hypoxic). 1.0 = every hypoxic week ranked above
    every normoxic one; a score that carries no information gives the share of hypoxic
    weeks. Equal scores count as one threshold (same definition as scikit-learn's
    average_precision_score)."""
    y_true = np.asarray(y_true, dtype=float)
    score = np.asarray(score, dtype=float)
    event = (y_true < threshold).astype(float)
    if event.sum() == 0:
        return float("nan")
    order = np.argsort(-score, kind="stable")
    s_sorted, e_sorted = score[order], event[order]
    # last position of every distinct score = one point on the precision-recall curve
    last_of_score = np.r_[True, s_sorted[1:] != s_sorted[:-1]]
    tp = e_sorted.cumsum()[last_of_score]
    precision = tp / (np.flatnonzero(last_of_score) + 1)
    recall = tp / event.sum()
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def freshest_forecasts(table: pd.DataFrame) -> pd.DataFrame:
    """One forecast per predicted week: the most recently issued one (smallest horizon).

    The forecast table has up to `decoder_length` forecasts per measured week (issued
    1, 2, ... weeks earlier). Counting them all makes every hypoxic week look like
    several events, so hypoxia detection is judged on one forecast per week."""
    if "Horizon" not in table.columns:
        return table
    return (table.sort_values(["Date", "Horizon"], kind="stable")
                .drop_duplicates("Date", keep="first"))


# Weeks between the last real measurement a forecast is based on and the week it
# predicts. With roughly monthly cruises this, not the horizon, is how far ahead a
# forecast really is. Both edges of a bin are inclusive (ages are whole weeks).
MEASUREMENT_AGE_BINS = [("1-2", 1, 2), ("3-4", 3, 4), ("5-6", 5, 6), ("7-10", 7, 10),
                        ("11+", 11, np.inf)]


def _detection_summary(y: np.ndarray, p10: np.ndarray, p50: np.ndarray,
                       event: np.ndarray) -> Dict:
    """Recall / precision of the two model alarm rules plus the median error."""
    out = {"n": int(len(y)), "n_hypoxic": int(event.sum())}
    if len(y):
        for name, alarm in (("P50<60", p50 < HYPOXIA_THRESHOLD), ("P10<60", p10 < HYPOXIA_THRESHOLD)):
            out[name] = {k: detection_scores(y, alarm)[k] for k in ("recall", "precision", "f1")}
        out["mae"] = float(np.mean(np.abs(p50 - y)))
    return out


def week_level_detection(t: pd.DataFrame, alarm_t: Optional[float] = None,
                         climatology_t: Optional[float] = None) -> Dict:
    """Hypoxia detection with ONE forecast per measured week.

    `t` must already hold a single forecast per week (freshest_forecasts of the scored
    rows). Reports the model alarm rules next to the same rules for the baselines, so
    it is direct to see whether the model finds more hypoxic weeks than the seasonal
    average or the last measurement would.

    Alarm rules: "P50<60" is the dashboard's moderate-risk rule, "P10<60" its low-risk
    rule (alarm as soon as hypoxia is inside the predicted range - it catches the most
    weeks at the price of more false alarms). alarm_t / climatology_t are cut-offs tuned
    on the training split by evaluate_forecast_table()."""
    y = t["Actual"].to_numpy(float)
    p10, p50 = t["P10"].to_numpy(float), t["P50"].to_numpy(float)
    event = y < HYPOXIA_THRESHOLD

    def rule(alarm: np.ndarray) -> Dict:
        d = detection_scores(y, alarm)
        d["missed_weeks"] = [d_.strftime("%Y-%m-%d")
                             for d_ in t.loc[event & ~alarm, "Date"]]
        return d

    scores = {"model": -p50}
    rules = {"model P50<60": rule(p50 < HYPOXIA_THRESHOLD),
             "model P10<60": rule(p10 < HYPOXIA_THRESHOLD)}
    if alarm_t is not None:
        rules[f"model P50<{alarm_t:g}"] = rule(p50 < alarm_t)
    for name in ("persistence", "climatology"):
        col = f"Baseline_{name}"
        if col not in t.columns:
            continue
        b = t[col].to_numpy(float)
        ok = np.isfinite(b)
        scores[name] = np.where(ok, -b, np.inf)
        rules[f"{name}<60"] = rule(ok & (b < HYPOXIA_THRESHOLD))
        if name == "climatology" and climatology_t is not None:
            rules[f"climatology<{climatology_t:g}"] = rule(ok & (b < climatology_t))

    hyp = event.nonzero()[0]
    hypoxic_mae = {"model": float(np.mean(np.abs(p50[hyp] - y[hyp]))) if len(hyp) else np.nan}
    for name in ("persistence", "climatology"):
        col = f"Baseline_{name}"
        if col in t.columns:
            b = t[col].to_numpy(float)[hyp]
            hypoxic_mae[name] = float(np.nanmean(np.abs(b - y[hyp]))) if len(hyp) else np.nan

    by_age = {}
    if "Weeks_since_last_measurement" in t.columns:
        age = t["Weeks_since_last_measurement"].to_numpy(float)
        for label, lo, hi in MEASUREMENT_AGE_BINS:
            m = (age >= lo) & (age < hi)
            if m.any():
                by_age[label] = _detection_summary(y[m], p10[m], p50[m], event[m])

    return {
        "n_weeks": int(len(t)),
        "n_hypoxic_weeks": int(event.sum()),
        "rules": rules,
        # Threshold-free: how well does the forecast rank hypoxic weeks above the rest?
        "average_precision": {k: average_precision(y, s) for k, s in scores.items()},
        # How accurate is the forecast while it is hypoxic?
        "hypoxic_week_mae": hypoxic_mae,
        "by_weeks_since_last_measurement": by_age,
    }


def hypoxia_objective(t: pd.DataFrame) -> Dict:
    """Score for hyperparameter tuning with hypoxia detection as the goal (lower = better).

    `t` holds one forecast per measured week (freshest_forecasts of the scored rows of
    the split to tune on). The score combines the two things that matter for an alert
    system, each in µmol/L so they can be added:
      detection    100 x (1 - average precision) of "actual < 60". One point of average
                   precision is worth 100 µmol/L, i.e. as much as a 100 µmol/L error on
                   every hypoxic week.
      accuracy     mean absolute error of P50 on the hypoxic weeks - being right where
                   it is hypoxic, not on the far more frequent normoxic weeks.
    The overall MAE is not part of it: it is dominated by normoxic weeks, so tuning on
    it trades hypoxia detection for accuracy elsewhere."""
    y = t["Actual"].to_numpy(float)
    p50 = t["P50"].to_numpy(float)
    hyp = y < HYPOXIA_THRESHOLD
    ap = average_precision(y, -p50)
    mae = float(np.mean(np.abs(p50[hyp] - y[hyp]))) if hyp.any() else float("nan")
    alarm = p50 < HYPOXIA_THRESHOLD
    return {
        "score": float(mae + 100.0 * (1.0 - ap)),
        "average_precision": ap,
        "hypoxic_mae": mae,
        "recall": float(np.mean(alarm[hyp])) if hyp.any() else float("nan"),
        "precision": float(np.mean(hyp[alarm])) if alarm.any() else float("nan"),
        "missed_weeks": int(np.sum(hyp & ~alarm)),
    }


def choose_alarm_threshold(y_true: np.ndarray, p50: np.ndarray,
                           candidates: np.ndarray = None,
                           threshold: float = HYPOXIA_THRESHOLD) -> float:
    """Alarm cut-off t for the rule "alarm if P50 < t" that maximises F1 on the given data.
    Choose it on TRAINING data and only then apply it to validation."""
    if candidates is None:
        candidates = np.arange(20.0, 121.0, 2.5)
    best_t, best_f1 = threshold, -1.0
    for t in candidates:
        f1 = detection_scores(y_true, p50 < t, threshold)["f1"]
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t


def _block(t: pd.DataFrame, alarm_t: Optional[float]) -> Dict:
    """Metrics for one subset of the forecast table (rows = real observations only)."""
    y = t["Actual"].to_numpy(float)
    p10, p50, p90 = (t[c].to_numpy(float) for c in ("P10", "P50", "P90"))
    out = {
        "n": int(len(t)),
        "model": calculate_standard_metrics(y, p50),
        "picp_p10_p90": float(calculate_picp(y, p10, p90)) if len(t) else np.nan,
        "mpiw": float(np.mean(p90 - p10)) if len(t) else np.nan,
        "baselines": {},
        "stratified": stratified_metrics_by_tier(y, p50, p10, p90),
        "hypoxia_detection": {
            "P50<60": detection_scores(y, p50 < HYPOXIA_THRESHOLD),
            "P10<60": detection_scores(y, p10 < HYPOXIA_THRESHOLD),
        },
    }
    if alarm_t is not None:
        out["hypoxia_detection"][f"P50<{alarm_t:g} (tuned on training)"] = detection_scores(y, p50 < alarm_t)
    for name in ("persistence", "climatology"):
        col = f"Baseline_{name}"
        if col in t.columns:
            ok = t[col].notna().to_numpy()
            out["baselines"][name] = calculate_standard_metrics(y[ok], t[col].to_numpy(float)[ok])
            out["baselines"][name]["model_mae_same_rows"] = (
                float(np.mean(np.abs(y[ok] - p50[ok]))) if ok.any() else np.nan)
    pers = out["baselines"].get("persistence")
    if pers and pers["n_samples"] and pers["mae"] > 0:
        # >0: model beats "repeat the last real measurement"; <0: it does not.
        out["skill_vs_persistence_mae"] = 1 - pers["model_mae_same_rows"] / pers["mae"]
    return out


def evaluate_forecast_table(table: pd.DataFrame, observed_only: bool = True) -> Dict:
    """Evaluate the long forecast table from forecast_eval.attach_truth_and_baselines().

    Scores only weeks with a real O2 measurement (Observed == 1) by default: interpolated
    targets are partly built from the future measurement and flatter every model.

    Besides the per-horizon blocks ("overall", "by_horizon" - each measured week counts
    once per horizon) it returns two views built around hypoxia detection:
      hypoxia_week_level      one forecast per measured week (the most recently issued):
                              model alarm rules vs the same rules for the baselines,
                              average precision, error on hypoxic weeks
      by_measurement_age      the same alarm rules grouped by how old the last real
                              measurement was in the predicted week

    Returns {"scope", "alarm_threshold", "overall": {split: block},
             "by_horizon": {split: {"1": block, ...}}}."""
    t = table.dropna(subset=["Actual", "P50"])
    if observed_only and "Observed" in t.columns:
        t = t[t["Observed"] == 1]

    train = t[t["Split"] == "training"]
    alarm_t = (choose_alarm_threshold(train["Actual"].to_numpy(float), train["P50"].to_numpy(float))
               if len(train) else None)

    # Week level: one forecast per measured week, alarm cut-offs tuned on training only
    weeks = freshest_forecasts(t)
    train_weeks = weeks[weeks["Split"] == "training"]
    week_alarm_t = (choose_alarm_threshold(train_weeks["Actual"].to_numpy(float),
                                           train_weeks["P50"].to_numpy(float))
                    if len(train_weeks) else None)
    climatology_t = None
    if len(train_weeks) and "Baseline_climatology" in train_weeks.columns:
        climatology_t = choose_alarm_threshold(train_weeks["Actual"].to_numpy(float),
                                               train_weeks["Baseline_climatology"].to_numpy(float))

    result = {
        "scope": "real O2 observations only" if observed_only else "all weeks (incl. imputed)",
        "alarm_threshold": {"rule": "alarm if P50 < t", "t": alarm_t,
                            "chosen_on": "training split, all horizons (max F1)"},
        "overall": {},
        "by_horizon": {},
        "hypoxia_week_level": {
            "scope": "one forecast per measured week (the most recently issued)",
            "alarm_thresholds": {"rule": "alarm if value < t", "model_P50": week_alarm_t,
                                 "climatology": climatology_t,
                                 "chosen_on": "training split, week level (max F1)"},
            "by_split": {},
        },
        "by_measurement_age": {},
    }
    for split, s in t.groupby("Split"):
        result["overall"][split] = _block(s, alarm_t)
        result["by_horizon"][split] = {str(int(h)): _block(g, alarm_t)
                                       for h, g in s.groupby("Horizon")}
        w = weeks[weeks["Split"] == split]
        result["hypoxia_week_level"]["by_split"][split] = week_level_detection(
            w, week_alarm_t, climatology_t)
        if "Weeks_since_last_measurement" in s.columns:
            age = s["Weeks_since_last_measurement"].to_numpy(float)
            for label, lo, hi in MEASUREMENT_AGE_BINS:
                g = s[(age >= lo) & (age <= hi)]
                if len(g):
                    result["by_measurement_age"].setdefault(split, {})[label] = _detection_summary(
                        g["Actual"].to_numpy(float), g["P10"].to_numpy(float),
                        g["P50"].to_numpy(float),
                        g["Actual"].to_numpy(float) < HYPOXIA_THRESHOLD)
    return result


def print_forecast_report(result: Dict) -> None:
    """Compact console table: model vs baselines per split and horizon."""
    print("\n" + "=" * 80)
    print(f"FORECAST EVALUATION ({result['scope']})")
    print("=" * 80)
    hdr = f"  {'split':<11}{'h':>3}{'n':>6}{'MAE':>8}{'RMSE':>8}{'bias':>8}{'PICP':>7}{'persist':>9}{'clim':>8}{'skill':>7}{'recall':>8}{'prec':>7}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for split in result["overall"]:
        rows = list(result["by_horizon"][split].items()) + [("all", result["overall"][split])]
        for h, b in rows:
            m, base = b["model"], b["baselines"]
            det = b["hypoxia_detection"]["P50<60"]
            print(f"  {split:<11}{h:>3}{b['n']:>6}{m['mae']:>8.1f}{m['rmse']:>8.1f}{m['bias']:>+8.1f}"
                  f"{b['picp_p10_p90']:>7.2f}"
                  f"{base.get('persistence', {}).get('mae', np.nan):>9.1f}"
                  f"{base.get('climatology', {}).get('mae', np.nan):>8.1f}"
                  f"{b.get('skill_vs_persistence_mae', np.nan):>+7.2f}"
                  f"{det['recall']:>8.2f}{det['precision']:>7.2f}")
    a = result["alarm_threshold"]
    print(f"\n  persist = repeat last REAL measurement before the forecast origin; "
          f"clim = training-period seasonal mean (±3 weeks)")
    print(f"  skill = 1 - MAE_model / MAE_persistence (>0 means the model beats persistence)")
    print(f"  recall/prec: hypoxia (<60) alarm when P50 < 60. Tuned alarm: {a['rule']} with t = {a['t']}")

    # Hypoxia detection with one forecast per measured week - the number that matters
    # for an alert system, next to the same alarm rules applied to the baselines.
    wk = result.get("hypoxia_week_level")
    if wk:
        print(f"\n  HYPOXIA (<{HYPOXIA_THRESHOLD:g}) DETECTION, one forecast per measured week "
              f"(the most recently issued)")
        for split, d in wk["by_split"].items():
            print(f"  {split}: {d['n_weeks']} measured weeks, {d['n_hypoxic_weeks']} hypoxic")
            print(f"    {'alarm rule':<24}{'recall':>8}{'prec':>7}{'F1':>7}{'missed':>8}")
            for name, r in d["rules"].items():
                print(f"    {name:<24}{r['recall']:>8.2f}{r['precision']:>7.2f}{r['f1']:>7.2f}"
                      f"{len(r['missed_weeks']):>8}")
            ap, hm = d["average_precision"], d["hypoxic_week_mae"]
            def _f(x):
                return f"{x:.2f}" if x is not None and np.isfinite(x) else "  n/a"
            print(f"    average precision: model {_f(ap.get('model'))}, persistence "
                  f"{_f(ap.get('persistence'))}, climatology {_f(ap.get('climatology'))}"
                  f"   | MAE on hypoxic weeks: model {_f(hm.get('model'))}")
        ages = result.get("by_measurement_age", {}).get("validation") \
            or next(iter(result.get("by_measurement_age", {}).values()), None)
        if ages:
            print("  by age of the last measurement in the predicted week "
                  "(validation, all horizons):")
            def _r(x):
                return f"{x:.2f}" if np.isfinite(x) else "  n/a"
            print(f"    {'weeks':<8}{'n':>5}{'hypoxic':>9}{'recall P50':>12}{'recall P10':>12}{'MAE':>8}")
            for label, b in ages.items():
                print(f"    {label:<8}{b['n']:>5}{b['n_hypoxic']:>9}{_r(b['P50<60']['recall']):>12}"
                      f"{_r(b['P10<60']['recall']):>12}{b['mae']:>8.1f}")
    print("=" * 80)
