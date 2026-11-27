"""Tests for the weekly resampling/imputation logic in src/pipeline.py."""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import pytest

from src.pipeline import prepare_weekly_series


def _single_depth_frame(o2_values: list[float]) -> pd.DataFrame:
    """One depth, one row per week starting 2020-01-06 (a Monday), with the given
    O2_umol_L values (use np.nan for missing weeks). Every other numeric column is a
    constant 1.0 so the test can focus on O2_umol_L's gap behavior."""
    dates = pd.date_range("2020-01-06", periods=len(o2_values), freq="W-MON")
    frame = pd.DataFrame(
        {
            "Date": dates,
            "Depth_m": 25.0,
            "O2_umol_L": o2_values,
            "Temp_C": 1.0,
            "Salinity": 1.0,
            "NO3": 1.0,
            "NO2": 1.0,
            "PO4": 1.0,
            "Silicate": 1.0,
            "Chl_a": 1.0,
            "Air_Temp_C": 1.0,
            "Wind_Speed_ms": 1.0,
            "Wind_Dir_deg": 1.0,
            "Wind_U": 1.0,
            "Wind_V": 1.0,
        }
    )
    return frame


def test_legacy_mode_interpolates_short_gaps_and_fills_edges():
    # LEGACY (causal=False, leaks future values - kept only for comparison):
    # leading NaN, 10.0, an 8-week interior gap (exactly at the limit), 20.0, trailing NaNs
    o2 = [np.nan, 10.0] + [np.nan] * 8 + [20.0] + [np.nan] * 3
    result = prepare_weekly_series(_single_depth_frame(o2), causal=False)

    assert result["O2_umol_L"].notna().all()
    assert result["O2_umol_L"].iloc[0] == pytest.approx(10.0)  # leading edge -> bfilled
    assert result["O2_umol_L"].iloc[-1] == pytest.approx(20.0)  # trailing edge -> ffilled
    # linearly interpolated between 10.0 (index 1) and 20.0 (index 10) across the gap
    assert result["O2_umol_L"].iloc[5] == pytest.approx(10.0 + (20.0 - 10.0) * 4 / 9)


def test_interior_gap_longer_than_limit_is_not_fully_fabricated():
    # a 10-week interior gap: only 8 of the 10 NaNs should get interpolated
    o2 = [10.0] + [np.nan] * 10 + [20.0]
    result = prepare_weekly_series(_single_depth_frame(o2))

    assert result["O2_umol_L"].isna().sum() == 2


def test_time_idx_and_month_encoding():
    o2 = [10.0, 11.0, 12.0]
    result = prepare_weekly_series(_single_depth_frame(o2))

    assert result["Time_Idx"].tolist() == [0, 1, 2]
    first_month = result["Date"].iloc[0].month
    assert result["month_sin"].iloc[0] == pytest.approx(np.sin(2 * np.pi * first_month / 12))
    assert result["month_cos"].iloc[0] == pytest.approx(np.cos(2 * np.pi * first_month / 12))


def test_target_provenance_flags():
    # leading NaN (edge), obs, 2-week interior gap (interpolated), obs, trailing NaN (edge)
    o2 = [np.nan, 10.0, np.nan, np.nan, 20.0, np.nan]
    result = prepare_weekly_series(_single_depth_frame(o2))

    assert result["O2_observed"].tolist() == [0.0, 1.0, 0.0, 0.0, 1.0, 0.0]
    assert result["O2_edge_filled"].tolist() == [1.0, 0.0, 0.0, 0.0, 0.0, 1.0]


def test_causal_mode_only_carries_past_measurements_forward():
    o2 = [np.nan, 10.0, np.nan, np.nan, 20.0, np.nan]
    result = prepare_weekly_series(_single_depth_frame(o2))  # causal is the default

    # no back-fill before the first measurement, no interpolation toward the next one
    assert np.isnan(result["O2_umol_L"].iloc[0])
    assert result["O2_umol_L"].tolist()[1:] == [10.0, 10.0, 10.0, 20.0, 20.0]
    # the interpolated curve still exists, for plots only
    assert result["O2_umol_L_interp"].iloc[2] == pytest.approx(10.0 + 10.0 / 3)


def test_causal_mode_respects_carry_forward_limit():
    o2 = [10.0] + [np.nan] * 10 + [20.0]
    result = prepare_weekly_series(_single_depth_frame(o2))

    assert result["O2_umol_L"].iloc[1:9].tolist() == [10.0] * 8  # limit = 8 weeks
    assert result["O2_umol_L"].iloc[9:11].isna().all()


def test_causal_inputs_do_not_change_when_future_data_changes():
    """Leakage test: altering measurements AFTER week k must not alter any value at weeks <= k."""
    o2 = [100.0, np.nan, np.nan, np.nan, 60.0, np.nan, np.nan, np.nan, 20.0, np.nan]
    base = _single_depth_frame(o2)
    future = base.copy()
    future.loc[4:, ["O2_umol_L", "Temp_C", "NO3"]] = [[5.0, 9.0, 9.0]] * (len(base) - 4)

    cols = ["O2_umol_L", "Temp_C", "NO3"]
    a = prepare_weekly_series(base)[cols].iloc[:4]
    b = prepare_weekly_series(future)[cols].iloc[:4]
    pd.testing.assert_frame_equal(a, b)

    # sanity: the legacy interpolation DOES leak, so this test can detect it
    a = prepare_weekly_series(base, causal=False)[cols].iloc[:4]
    b = prepare_weekly_series(future, causal=False)[cols].iloc[:4]
    assert not a.equals(b)


def test_reanalysis_is_lagged_in_causal_mode(monkeypatch):
    from src import copernicus_reanalysis, pipeline

    o2 = [10.0] + [np.nan] * 20  # one measurement, then a long gap the reanalysis fills
    frame = _single_depth_frame(o2)
    dates = pd.date_range("2019-06-03", periods=60, freq="W-MON")
    reanalysis = pd.DataFrame({"Date": dates, "Depth_m": 25.0,
                               "O2_umol_L": np.arange(len(dates), dtype=float)})
    monkeypatch.setattr(copernicus_reanalysis, "load_or_fetch_reanalysis", lambda **k: reanalysis)

    result = prepare_weekly_series(frame, use_reanalysis=True).set_index("Date")
    week = pd.Timestamp("2020-04-06")  # beyond the 8-week carry-forward -> reanalysis
    lagged = week - pd.Timedelta(weeks=pipeline.REANALYSIS_CAUSAL_LAG_WEEKS)
    assert result.loc[week, "O2_umol_L"] == reanalysis.set_index("Date").loc[lagged, "O2_umol_L"]
