"""One shared data-preparation entry point for every script (train, tune, predict,
evaluate, dashboard, notebook), so they all see exactly the same rows and columns.

Phases 2-5: ingestion -> weekly resampling/imputation -> 25 m target -> features ->
labels/weights, then the clean-up that used to be a bare `dropna()` in six places:

1. Rows whose O2 target was copied from the series edge (before the first / after the
   last real 25 m O2 measurement) are removed. Before this fix the leading-edge back-fill
   turned the first 1972 measurement into 10 years of a constant 383.77 umol/L
   (1957-1967), ~21% of the old dataset.
2. Rows before `start_date` (default 1988-01-01) are removed. Earlier data is sparse,
   separated from the rest by a ~20-year gap, and pre-dates the reanalysis.
3. Only NaNs in columns the model actually uses drop a row.

Imputation is CAUSAL by default (pipeline.CAUSAL_IMPUTATION): every input value of a
week only uses measurements taken at or before that week. Consequently a non-measured
week's target is just the last measurement carried forward (a stale copy, not an
estimate), so it always gets loss weight 0 - only real measurements are learned from.
"""

import pandas as pd

from src import data_ingestion, features, labeling, pipeline

MODEL_START_DATE = "1988-01-01"
TARGET = "O2_umol_L"
WEIGHT = "sample_weight"


def required_columns(df: pd.DataFrame) -> list[str]:
    """Columns that must be non-NaN for a row to be usable by TimeSeriesDataSet."""
    model_cols = features.MODEL_KNOWN_REALS + [
        c for c in features.MODEL_UNKNOWN_REALS if c in df.columns
    ]
    return ["Date", "Time_Idx", TARGET, WEIGHT, *model_cols]


def build_model_frame(
    use_reanalysis: bool = True,
    allow_download: bool = True,
    start_date: str | None = MODEL_START_DATE,
    filled_target_weight: float | None = None,
    verbose: bool = True,
    causal: bool | None = None,
) -> pd.DataFrame:
    """Return the cleaned, labeled 25 m weekly frame ready for src/dataset.py.

    Args:
        use_reanalysis: Fill gaps with Copernicus reanalysis (1993+).
        allow_download: Allow downloading reanalysis when not cached.
        start_date: Drop rows before this date (None keeps everything).
        filled_target_weight: Loss-weight multiplier for imputed targets
            (None -> labeling.FILLED_TARGET_WEIGHT).
        verbose: Print a short summary of what was kept/dropped.
        causal: Past-only imputation (None -> pipeline.CAUSAL_IMPUTATION).
    """
    log = print if verbose else (lambda *a, **k: None)
    if causal is None:
        causal = pipeline.CAUSAL_IMPUTATION
    if causal:
        requested = labeling.FILLED_TARGET_WEIGHT if filled_target_weight is None else filled_target_weight
        if requested:
            log(f"[prepare] filled_target_weight={requested} ignored: with causal imputation a "
                f"non-measured week's target is a stale copy, so its weight is 0")
        filled_target_weight = 0.0
    log(f"[prepare] Imputation: {'CAUSAL (past values only)' if causal else 'LEGACY interpolation (leaks future values!)'}")

    df_combined = data_ingestion.load_and_clean_boknis_data()
    df_weekly = pipeline.prepare_weekly_series(
        df_combined, use_reanalysis=use_reanalysis, allow_download=allow_download, causal=causal
    )
    df_25m = labeling.select_target_series(df_weekly)
    df_features = features.engineer_features(df_25m, df_weekly)
    df = labeling.label_hypoxia_risk(df_features, filled_target_weight=filled_target_weight)
    log(f"[prepare] 25 m weekly rows: {len(df)}")

    if "O2_edge_filled" in df.columns:
        edge = df["O2_edge_filled"] == 1
        df = df[~edge]
        log(f"[prepare] Dropped {int(edge.sum())} rows whose O2 was copied from the series edge")

    if start_date is not None:
        early = df["Date"] < pd.Timestamp(start_date)
        df = df[~early]
        log(f"[prepare] Dropped {int(early.sum())} rows before {start_date}")

    cols = required_columns(df)
    before = len(df)
    df = df.dropna(subset=cols).sort_values("Date").reset_index(drop=True)
    log(f"[prepare] Dropped {before - len(df)} rows with NaN in model columns")

    if "O2_observed" in df.columns:
        n_obs = int((df["O2_observed"] == 1).sum())
        log(f"[prepare] Final rows: {len(df)} ({df['Date'].min().date()} to "
            f"{df['Date'].max().date()}), real O2 observations: {n_obs} "
            f"({n_obs / max(len(df), 1):.0%}); only these are scored")
    return df
