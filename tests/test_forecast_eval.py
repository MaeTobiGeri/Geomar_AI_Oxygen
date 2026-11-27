"""Tests for src/forecast_eval.py and the forecast-table metrics in src/metrics.py.

The alignment test is the regression test for the Nov 2026 bug where every exported
prediction was stored under a date 3 weeks after the week it actually forecast."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import pytest

from src import metrics


def _synthetic_frame(n_weeks: int = 120) -> pd.DataFrame:
    dates = pd.date_range("2000-01-03", periods=n_weeks, freq="W-MON")
    t = np.arange(n_weeks)
    o2 = 200 + 150 * np.sin(2 * np.pi * t / 52)
    observed = (t % 4 == 0).astype(float)
    df = pd.DataFrame({
        "Date": dates,
        "Depth_m": 25.0,
        "Time_Idx": t,
        "O2_umol_L": o2,
        "O2_observed": observed,
        "sample_weight": observed,
        "month_sin": np.sin(2 * np.pi * dates.month / 12),
        "month_cos": np.cos(2 * np.pi * dates.month / 12),
        "Temp_C": 10 + 5 * np.cos(2 * np.pi * t / 52),
    })
    # drop a block to create a gap (allow_missing_timesteps path)
    return df[(t < 60) | (t > 64)].reset_index(drop=True)


def test_predict_windows_maps_every_step_to_the_week_it_predicts():
    pytest.importorskip("pytorch_forecasting")
    import lightning.pytorch as pl
    from src import dataset, model, forecast_eval

    df = _synthetic_frame()
    train_df, val_df = dataset.split_train_validation(df, 0.8)
    train_dl, val_dl, tds = dataset.create_dataloaders(
        train_df, val_df, batch_size=16, encoder_length=8, decoder_length=4,
        time_varying_unknown_reals=["Temp_C"],
    )
    tft = model.create_tft_model(tds, {"hidden_size": 4, "hidden_continuous_size": 2})
    pl.Trainer(max_epochs=1, logger=False, enable_checkpointing=False,
               enable_progress_bar=False, enable_model_summary=False).fit(tft, train_dl, val_dl)

    # Ground truth for alignment: the target pytorch-forecasting itself attaches to each
    # decoder step must equal the actual O2 on the date we store the forecast under.
    ds = forecast_eval.build_dataset_like_model(tft, df)
    pred = tft.predict(ds.to_dataloader(train=False, batch_size=64), mode="quantiles",
                       return_x=True, return_y=True,
                       trainer_kwargs=dict(logger=False, enable_progress_bar=False))
    by_idx = dict(zip(df["Time_Idx"], df["O2_umol_L"]))
    ti = pred.x["decoder_time_idx"].detach().cpu().numpy()
    y = pred.y[0].detach().cpu().numpy()
    lengths = pred.x["decoder_lengths"].detach().cpu().numpy()
    checked = 0
    for i in range(len(ti)):
        for h in range(lengths[i]):
            if ti[i, h] in by_idx:
                assert y[i, h] == pytest.approx(by_idx[ti[i, h]], rel=1e-5)
                checked += 1
    assert checked > 0

    fc = forecast_eval.predict_windows(tft, df)
    assert not fc.duplicated(["Time_Idx", "Horizon"]).any()
    assert (fc["P10"] <= fc["P50"]).all() and (fc["P50"] <= fc["P90"]).all()
    assert set(fc["Horizon"]) == {1, 2, 3, 4}
    assert ((fc["Date"] - fc["Origin_Date"]).dt.days == 7 * fc["Horizon"]).all()
    merged = fc.merge(df[["Time_Idx", "Date"]], on="Time_Idx", suffixes=("", "_df"))
    assert (merged["Date"] == merged["Date_df"]).all()

    # forecast_from (dashboard) must agree with the batched forecasts from the same origin
    origin = fc[(fc["Horizon"] == 1) & (fc["Encoder_Length"] == 8)]["Origin_Date"].iloc[5]
    future = forecast_eval.forecast_from(tft, df, origin)
    ref = fc[(fc["Origin_Date"] == origin) & (fc["Encoder_Length"] == 8)].sort_values("Horizon")
    np.testing.assert_allclose(future["p50"][: len(ref)], ref["P50"].to_numpy(), rtol=1e-4)


def test_baselines_and_observed_only_scoring():
    pytest.importorskip("pytorch_forecasting")
    from src import forecast_eval

    df = _synthetic_frame()
    fc = pd.DataFrame({
        "Time_Idx": df["Time_Idx"], "Horizon": 1,
        "P10": df["O2_umol_L"] - 10, "P50": df["O2_umol_L"], "P90": df["O2_umol_L"] + 10,
        "Date": df["Date"],
    })
    fc["Origin_Date"] = fc["Date"] - pd.Timedelta(days=7)
    table = forecast_eval.attach_truth_and_baselines(fc, df, df["Date"].iloc[80])

    # Persistence = last REAL measurement at or before the origin (never the target week)
    obs = df[df["O2_observed"] == 1].set_index("Date")["O2_umol_L"]
    row = table.iloc[30]
    expected = obs[obs.index <= row["Origin_Date"]].iloc[-1]
    assert row["Baseline_persistence"] == pytest.approx(expected)

    res = metrics.evaluate_forecast_table(table)
    v = res["overall"]["validation"]
    assert v["n"] == int(table[(table["Split"] == "validation")]["Observed"].sum())
    assert v["model"]["mae"] == pytest.approx(0.0)
    assert v["picp_p10_p90"] == pytest.approx(1.0)
    assert v["skill_vs_persistence_mae"] == pytest.approx(1.0)


def test_smape_is_finite_when_actual_is_zero():
    m = metrics.calculate_standard_metrics(np.array([0.0, 50.0]), np.array([5.0, 50.0]))
    assert np.isfinite(m["smape"])
    assert "mape" not in m


def test_detection_scores():
    y = np.array([10.0, 50.0, 70.0, 100.0])
    d = metrics.detection_scores(y, np.array([True, False, True, False]))
    assert d["precision"] == pytest.approx(0.5)
    assert d["recall"] == pytest.approx(0.5)
