"""Resample the harmonized ocean+weather data to a weekly grid and impute gaps.

Follows Documentation/SPEC.md section 4.

CAUSAL IMPUTATION (default since Nov 2026)
------------------------------------------
Cruises happen roughly monthly, so most weeks have no measurement. They used to be filled
by LINEAR INTERPOLATION between the previous and the NEXT measurement. Every filled week
therefore contained information from the future: one week before a cruise the series
already sat ~3/4 of the way to that cruise's value, and its week-over-week slope pointed
exactly at it. The model saw these values as inputs and was scored on the very
measurement they were built from (data leakage; it made 1-week-ahead forecasts look far
better than any real forecast can be).

With `causal=True` each week instead carries the LAST REAL MEASUREMENT at or before that
week forward (for at most INTERPOLATION_LIMIT_WEEKS weeks); nothing after the week is
used. Copernicus reanalysis gap-filling is lagged by REANALYSIS_CAUSAL_LAG_WEEKS for the
same reason. The old interpolated O2 is kept as `O2_umol_L_interp` for PLOTS ONLY.
`causal=False` restores the old behaviour (only for comparison).
"""

import numpy as np
import pandas as pd

NUMERIC_COLUMNS = [
    "Depth_m",
    "Temp_C",
    "Salinity",
    "NO3",
    "NO2",
    "PO4",
    "Silicate",
    "O2_umol_L",
    "Chl_a",
]

# Columns actually resampled/imputed per depth. Depth_m itself is excluded: within a
# depth group it's already a constant, not a series to interpolate.
IMPUTED_COLUMNS = [c for c in NUMERIC_COLUMNS if c != "Depth_m"]

INTERPOLATION_LIMIT_WEEKS = 8

# Use only past information for imputation (see module docstring). Do not switch off for
# model training/evaluation; `False` exists only to reproduce the old, leaky numbers.
CAUSAL_IMPUTATION = True

# The cached reanalysis is monthly means placed mid-month and linearly interpolated to
# weeks, so a weekly value depends on the FOLLOWING month's mean, which is complete at most
# ~48 days later. Shifting it 7 weeks (49 days) later means every value used at week t was
# fully known before t.
REANALYSIS_CAUSAL_LAG_WEEKS = 7

# Interpolated O2 (between real measurements) - for plots/visual reference only, never a
# model input or target.
O2_PLOT_COLUMN = "O2_umol_L_interp"

# Target provenance flags (per depth, per week), recorded BEFORE any imputation:
#   O2_observed    1.0 = a real O2 measurement fell in this week, 0.0 = imputed
#   O2_edge_filled 1.0 = week lies before the first / after the last O2 measurement of
#                  this depth, i.e. the value was copied from the series edge (fabricated)
# Interpolated and reanalysis-filled weeks have O2_observed == 0. They may still serve as
# model INPUTS, but must not be scored as targets (see labeling.FILLED_TARGET_WEIGHT).
TARGET_FLAG_COLUMNS = ["O2_observed", "O2_edge_filled"]


def _resample_one_depth(
    depth_df: pd.DataFrame, weekly_dates: pd.DatetimeIndex, depth: float, causal: bool = True
) -> pd.DataFrame:
    # W-MON bins are closed/labelled on the RIGHT: a week labelled Monday d holds samples
    # from (d-7, d], so a row never contains a measurement taken after its own date.
    resampled = depth_df.resample("W-MON").mean().reindex(weekly_dates)
    resampled["Depth_m"] = depth

    observed = resampled["O2_umol_L"].notna()
    resampled["O2_observed"] = observed.astype(float)
    if observed.any():
        first, last = observed.idxmax(), observed[::-1].idxmax()
        edge = (resampled.index < first) | (resampled.index > last)
    else:
        edge = np.ones(len(resampled), dtype=bool)
    resampled["O2_edge_filled"] = edge.astype(float)

    # Visual-only interpolated O2 (uses the NEXT measurement -> never a model input)
    resampled[O2_PLOT_COLUMN] = resampled["O2_umol_L"].interpolate(
        method="linear", limit=INTERPOLATION_LIMIT_WEEKS, limit_area="inside"
    )

    if causal:
        # Carry the last real measurement forward for at most the limit; never look ahead
        # (no interpolation toward the next cruise, no back-filling of leading edges).
        resampled[IMPUTED_COLUMNS] = resampled[IMPUTED_COLUMNS].ffill(limit=INTERPOLATION_LIMIT_WEEKS)
        return resampled

    # Legacy (leaky) imputation: interpolate genuine short gaps (<= the limit, strictly
    # between two real observations); a longer interior gap is left as NaN (SPEC.md §4).
    # limit_area="outside" then fills only the series' leading/trailing edges.
    resampled[IMPUTED_COLUMNS] = resampled[IMPUTED_COLUMNS].interpolate(
        method="linear", limit=INTERPOLATION_LIMIT_WEEKS, limit_area="inside"
    )
    resampled[IMPUTED_COLUMNS] = (
        resampled[IMPUTED_COLUMNS].bfill(limit_area="outside").ffill(limit_area="outside")
    )
    return resampled


def _add_calendar_columns(weekly: pd.DataFrame, sample_dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Recompute the calendar/sampling columns from data_ingestion for EVERY week.

    data_ingestion computes them per raw sampling date, so after resampling they only
    exist in weeks that had a cruise (~13% of weeks) and the rest would be dropped as NaN
    even when every measurement is present (observed, interpolated or reanalysis).
    Season_* and Years_since_start are pure functions of the date. Days_since_prev and
    Segment_ID are carried from the most recent real sampling date at or before the week,
    so Days_since_prev becomes "days since the last actual measurement" (data freshness)."""
    weekly = weekly.copy()
    dates = weekly["Date"]

    if {"Season_sin", "Season_cos"} & set(weekly.columns):
        days_in_year = np.where(dates.dt.is_leap_year, 366, 365)
        weekly["Season_sin"] = np.sin(2 * np.pi * dates.dt.dayofyear / days_in_year)
        weekly["Season_cos"] = np.cos(2 * np.pi * dates.dt.dayofyear / days_in_year)

    if "Years_since_start" in weekly.columns:
        weekly["Years_since_start"] = (dates - sample_dates.min()).dt.days / 365.25

    carried = [c for c in ("Days_since_prev", "Segment_ID") if c in weekly.columns]
    if carried:
        samples = (
            pd.DataFrame({"Sample_Date": sample_dates})
            .drop_duplicates()
            .sort_values("Sample_Date")
            .reset_index(drop=True)
        )
        segment_lookup = weekly[["Date"]].drop_duplicates().sort_values("Date")
        segment_lookup = pd.merge_asof(
            segment_lookup, samples, left_on="Date", right_on="Sample_Date", direction="backward"
        )
        if "Segment_ID" in weekly.columns:
            # Segment of each sampling date, as assigned in data_ingestion
            segment_by_sample = (
                weekly.dropna(subset=["Segment_ID"]).groupby("Date")["Segment_ID"].first()
            )
        weekly = weekly.drop(columns=carried).merge(segment_lookup, on="Date", how="left")
        if "Days_since_prev" in carried:
            weekly["Days_since_prev"] = (weekly["Date"] - weekly["Sample_Date"]).dt.days.astype(float)
        if "Segment_ID" in carried:
            weekly["Segment_ID"] = (
                weekly["Date"].map(segment_by_sample).groupby(weekly["Depth_m"]).ffill().bfill()
            )
        weekly = weekly.drop(columns="Sample_Date")

    return weekly


def prepare_weekly_series(
    df: pd.DataFrame,
    use_reanalysis: bool = False,
    allow_download: bool = True,
    causal: bool | None = None,
) -> pd.DataFrame:
    """Return `df` resampled to one row per depth per week, gaps imputed, with Time_Idx
    and cyclical month encodings added.

    With `use_reanalysis`, weeks still missing after short-gap interpolation are filled
    from Copernicus reanalysis (1 m and 25 m, 1993+) and `<var>_source` columns mark
    which values came from the model (see src/copernicus_reanalysis.py).

    `causal` (default CAUSAL_IMPUTATION): impute with past values only (see module
    docstring)."""
    if causal is None:
        causal = CAUSAL_IMPUTATION
    df = df.copy()
    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.set_index("Date")
    weekly_dates = pd.date_range(start=df.index.min(), end=df.index.max(), freq="W-MON")

    depths = df["Depth_m"].dropna().unique()
    weekly = pd.concat(
        [_resample_one_depth(df[df["Depth_m"] == depth], weekly_dates, depth, causal=causal)
         for depth in depths]
    )
    weekly = weekly.reset_index().rename(columns={"index": "Date"})
    weekly = _add_calendar_columns(weekly, sample_dates=df.index)

    if use_reanalysis:
        from src import copernicus_reanalysis

        reanalysis = copernicus_reanalysis.load_or_fetch_reanalysis(allow_download=allow_download)
        if reanalysis is not None and causal:
            reanalysis = reanalysis.copy()
            reanalysis["Date"] = reanalysis["Date"] + pd.Timedelta(weeks=REANALYSIS_CAUSAL_LAG_WEEKS)
            print(f"[Reanalysis] Lagged by {REANALYSIS_CAUSAL_LAG_WEEKS} weeks (causal: only "
                  f"monthly means completed before each week are used)")
        if reanalysis is not None:
            weekly = copernicus_reanalysis.fill_gaps(weekly, reanalysis)
            filled = {
                c.removesuffix("_source"): int(weekly[c].sum())
                for c in weekly.columns
                if c.endswith("_source")
            }
            print(f"[Reanalysis] Weekly values filled from reanalysis: {filled}")

    unique_dates = weekly["Date"].sort_values().unique()
    time_idx_by_date = {date: idx for idx, date in enumerate(unique_dates)}
    weekly["Time_Idx"] = weekly["Date"].map(time_idx_by_date)
    weekly["month_sin"] = np.sin(2 * np.pi * weekly["Date"].dt.month / 12)
    weekly["month_cos"] = np.cos(2 * np.pi * weekly["Date"].dt.month / 12)

    return weekly.sort_values(["Date", "Depth_m"]).reset_index(drop=True)
