"""Tests for src/forecast_eval.py and the forecast-table metrics in src/metrics.py.

The alignment test is the regression test for the Nov 2026 bug where every exported
prediction was stored under a date 3 weeks after the week it actually forecast."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import pytest
import torch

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

    # Age of that measurement in the predicted week (4-weekly cruises -> 1 + 3 = 4 weeks)
    assert row["Last_Obs_Date"] == obs[obs.index <= row["Origin_Date"]].index[-1]
    assert row["Weeks_since_last_measurement"] == pytest.approx(
        (row["Date"] - row["Last_Obs_Date"]).days / 7)

    res = metrics.evaluate_forecast_table(table)
    v = res["overall"]["validation"]
    assert v["n"] == int(table[(table["Split"] == "validation")]["Observed"].sum())
    assert v["model"]["mae"] == pytest.approx(0.0)
    assert v["picp_p10_p90"] == pytest.approx(1.0)
    assert v["skill_vs_persistence_mae"] == pytest.approx(1.0)
    # detection grouped by the age of the last measurement, in weeks
    ages = res["by_measurement_age"]["validation"]
    # 4-weekly cruises: every measured week is forecast from a measurement 4 weeks old
    # -> all of them fall in the bin "3-4"
    assert {label: b["n"] for label, b in ages.items()} == {"3-4": v["n"]}
    assert all(0.0 <= b["P10<60"]["recall"] <= 1.0 for b in ages.values())


def test_freshest_forecasts_keep_one_forecast_per_week():
    from src import metrics

    weeks = pd.date_range("2020-01-06", periods=3, freq="W-MON")
    table = pd.DataFrame({
        "Date": [d for d in weeks for _ in range(4)],
        "Horizon": [1, 2, 3, 4] * 3,
        "P50": [10.0, 11.0, 12.0, 13.0] * 3,
    })
    latest = metrics.freshest_forecasts(table)
    assert len(latest) == 3
    assert list(latest["Horizon"]) == [1, 1, 1] and list(latest["P50"]) == [10.0] * 3
    # without a Horizon column every row is already one forecast per week
    assert len(metrics.freshest_forecasts(latest)) == 3


def test_week_level_detection_counts_each_hypoxic_week_once():
    from src import metrics

    # 6 measured weeks: weeks 1, 3, 5 hypoxic. The forecast misses week 3, raises a
    # false alarm on week 6; P10 < 60 for all hypoxic weeks plus one more.
    t = pd.DataFrame({
        "Date": pd.date_range("2020-08-03", periods=6, freq="W-MON"),
        "Actual": [20.0, 200.0, 40.0, 250.0, 10.0, 150.0],
        "P10": [5.0, 100.0, 50.0, 200.0, 5.0, 30.0],
        "P50": [25.0, 180.0, 95.0, 230.0, 15.0, 50.0],
        "Baseline_persistence": [20.0, 20.0, 200.0, 40.0, 250.0, 10.0],
        "Baseline_climatology": [50.0, 150.0, 50.0, 150.0, 50.0, 50.0],
    })
    d = metrics.week_level_detection(t, alarm_t=60.0, climatology_t=60.0)
    assert d["n_weeks"] == 6 and d["n_hypoxic_weeks"] == 3
    assert d["rules"]["model P50<60"]["recall"] == pytest.approx(2 / 3)
    assert d["rules"]["model P50<60"]["precision"] == pytest.approx(2 / 3)
    assert d["rules"]["model P50<60"]["missed_weeks"] == ["2020-08-17"]
    assert d["rules"]["model P10<60"]["recall"] == pytest.approx(1.0)
    assert d["rules"]["model P10<60"]["precision"] == pytest.approx(3 / 4)
    assert d["rules"]["model P10<60"]["missed_weeks"] == []
    assert d["rules"]["persistence<60"]["recall"] == pytest.approx(1 / 3)
    assert d["rules"]["persistence<60"]["precision"] == pytest.approx(1 / 4)
    assert d["rules"]["climatology<60"]["recall"] == pytest.approx(1.0)
    assert d["rules"]["climatology<60"]["precision"] == pytest.approx(3 / 4)
    # error on the hypoxic weeks only
    assert d["hypoxic_week_mae"]["model"] == pytest.approx((5 + 55 + 5) / 3)
    assert d["hypoxic_week_mae"]["climatology"] == pytest.approx((30 + 10 + 40) / 3)
    # thresholds are tuned on training and only applied here: the tuned rule is listed too
    assert d["rules"]["model P50<60"]["n_alarms"] == 3
    assert "model P50<60" in d["rules"]

    h = metrics.hypoxia_objective(t)
    assert h["average_precision"] == pytest.approx(d["average_precision"]["model"])
    assert h["missed_weeks"] == 1
    assert h["score"] == pytest.approx(h["hypoxic_mae"] + 100 * (1 - h["average_precision"]))
    # a forecast that ranks the hypoxic weeks last scores worse than one ranking them first
    worst = t.assign(P50=[300.0, 10.0, 300.0, 10.0, 300.0, 10.0])
    assert metrics.hypoxia_objective(worst)["score"] > h["score"]


def test_average_precision_values():
    from src import metrics

    y = np.array([10.0, 200.0, 20.0, 250.0])
    # perfect ranking: hypoxic weeks have the lowest forecast
    assert metrics.average_precision(y, -np.array([10.0, 200.0, 20.0, 250.0])) == pytest.approx(1.0)
    # worst ranking: precision 1/3 at the first hypoxic week, 2/4 at the second
    assert metrics.average_precision(y, -np.array([250.0, 10.0, 200.0, 20.0])) == pytest.approx(
        (1 / 3 + 2 / 4) / 2)
    # no information at all -> the base rate
    assert metrics.average_precision(y, np.zeros(4)) == pytest.approx(0.5)
    assert np.isnan(metrics.average_precision(np.array([100.0, 200.0]), np.array([1.0, 2.0])))


def test_without_future_inputs_hides_the_predicted_weeks():
    """The model must not be shown the inputs of the weeks it forecasts."""
    pytest.importorskip("pytorch_forecasting")
    from src import dataset, forecast_eval

    df = _synthetic_frame()
    df["O2_last_obs"] = df["O2_umol_L"].where(df["O2_observed"] == 1).ffill()
    train_df, val_df = dataset.split_train_validation(df, 0.8)
    _, val_dl, tds = dataset.create_dataloaders(
        train_df, val_df, batch_size=16, encoder_length=8, decoder_length=4,
        time_varying_unknown_reals=["Temp_C", "O2_last_obs"],
    )
    unk = forecast_eval._unknown_input_columns(tds)
    assert {tds.reals[i] for i in unk} >= {"Temp_C", "O2_last_obs"}
    assert "month_sin" in tds.time_varying_known_reals

    x = next(iter(val_dl))[0]
    last = x["encoder_lengths"] - 1
    for j in unk:
        at_origin = x["encoder_cont"][torch.arange(len(last)), last, j]
        # every predicted step carries the forecast-origin value ...
        assert torch.equal(x["decoder_cont"][:, :, j], at_origin[:, None].expand(-1, x["decoder_cont"].shape[1]))
    # ... while inputs known in advance still vary over the predicted weeks
    known = [i for i, c in enumerate(tds.reals) if c in tds.time_varying_known_reals]
    assert any((x["decoder_cont"][:, :, j] != x["decoder_cont"][:, :1, j]).any().item()
               for j in known)

    # and it is exactly what the dashboard forecast does: same model, same origin
    import lightning.pytorch as pl
    from src import model
    tft = model.create_tft_model(tds, {"hidden_size": 4, "hidden_continuous_size": 2})
    train_dl, _, _ = dataset.create_dataloaders(
        train_df, val_df, batch_size=16, encoder_length=8, decoder_length=4,
        time_varying_unknown_reals=["Temp_C", "O2_last_obs"],
    )
    pl.Trainer(max_epochs=3, logger=False, enable_checkpointing=False, enable_progress_bar=False,
               enable_model_summary=False).fit(tft, train_dl, val_dl)
    fc = forecast_eval.predict_windows(tft, df)
    origin = fc[(fc["Horizon"] == 1) & (fc["Encoder_Length"] == 8)]["Origin_Date"].iloc[5]
    future = forecast_eval.forecast_from(tft, df, origin)
    ref = fc[(fc["Origin_Date"] == origin) & (fc["Encoder_Length"] == 8)].sort_values("Horizon")
    np.testing.assert_allclose(future["p50"][: len(ref)], ref["P50"].to_numpy(), rtol=1e-4)


def test_teacher_forcing_changes_what_the_model_is_shown():
    """teacher_forcing=True hands the model the real inputs of the predicted weeks - the
    behaviour of earlier runs that the default now avoids."""
    pytest.importorskip("pytorch_forecasting")
    from src import dataset, forecast_eval

    df = _synthetic_frame()
    df["O2_last_obs"] = df["O2_umol_L"].where(df["O2_observed"] == 1).ffill()
    kwargs = dict(batch_size=16, encoder_length=8, decoder_length=4,
                  time_varying_unknown_reals=["Temp_C", "O2_last_obs"])
    train_df, val_df = dataset.split_train_validation(df, 0.8)
    train_dl, _, tds = dataset.create_dataloaders(train_df, val_df, **kwargs)
    j = tds.reals.index("Temp_C")
    val_dl = dataset.create_dataloaders(train_df, val_df, **kwargs)[1]
    hidden = next(iter(val_dl))[0]
    plain = next(iter(val_dl.dataset.to_dataloader(train=False, batch_size=160, num_workers=0)))[0]
    # without the fix the predicted weeks carry their real (weekly changing) temperature
    assert (plain["decoder_cont"][:, 1, j] != plain["decoder_cont"][:, 0, j]).any()
    assert (hidden["decoder_cont"][:, :, j] == hidden["decoder_cont"][:, :1, j]).all()
    # the encoder (the past) is untouched
    assert torch.equal(plain["encoder_cont"], hidden["encoder_cont"])


def test_smape_is_finite_when_actual_is_zero():
    m = metrics.calculate_standard_metrics(np.array([0.0, 50.0]), np.array([5.0, 50.0]))
    assert np.isfinite(m["smape"])
    assert "mape" not in m


def test_detection_scores():
    y = np.array([10.0, 50.0, 70.0, 100.0])
    d = metrics.detection_scores(y, np.array([True, False, True, False]))
    assert d["precision"] == pytest.approx(0.5)
    assert d["recall"] == pytest.approx(0.5)
