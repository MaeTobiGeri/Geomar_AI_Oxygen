"""Batched multi-horizon forecasts with correct date alignment, plus baselines.

Replaces the old one-`predict()`-call-per-row loop in generate_full_predictions.py, which
(1) labeled each forecast with the date 3 weeks after the week it actually predicted
(predict=True decodes the LAST `decoder_length` rows of the context, but the result was
stored under the context's final date), (2) kept only horizon 1, (3) fitted a fresh
target normalizer on the full data instead of the one the model was trained with, and
(4) took 30-60 minutes.

Here every forecast window is predicted in one call. Each output step is mapped to its
own target week through `x["decoder_time_idx"]`, so alignment is exact by construction,
including across gaps (allow_missing_timesteps).
"""

import numpy as np
import pandas as pd
from pytorch_forecasting import TimeSeriesDataSet

TARGET = "O2_umol_L"
PLOT_COLUMN = "O2_umol_L_interp"  # interpolated O2, for plots only (pipeline.O2_PLOT_COLUMN)
CLIMATOLOGY_HALF_WINDOW_WEEKS = 3


def _unknown_input_columns(dataset) -> list:
    """Positions (in the `encoder_cont` / `decoder_cont` tensors) of the inputs the model
    cannot know in advance, i.e. every real that is not known in advance.

    Known in advance are the `time_varying_known_reals` plus the two inputs the dataset
    adds by itself (`relative_time_idx`, `encoder_length`): the dataset does not list
    the latter in `time_varying_known_reals`, but they follow from the calendar."""
    known = set(dataset.time_varying_known_reals)
    if getattr(dataset, "add_relative_time_idx", False):
        known.add("relative_time_idx")
    if getattr(dataset, "add_encoder_length", False):
        known.add("encoder_length")
    unknown = [c for c in dataset.reals if c not in known]
    return [dataset.reals.index(c) for c in unknown]


def hide_future_inputs(x: dict, unknown_idx: list) -> None:
    """In a batch `x`, set every input the model cannot know in advance to its value at
    the forecast origin (the last encoder step) for the whole predicted window (in place).

    Inputs known in advance (calendar, relative time index) are left untouched."""
    if not unknown_idx:
        return
    enc = x["encoder_cont"][..., unknown_idx]  # (batch, encoder steps, n unknown)
    origin = (x["encoder_lengths"] - 1).clamp(min=0).view(-1, 1, 1).expand(-1, 1, enc.shape[-1])
    x["decoder_cont"][..., unknown_idx] = enc.gather(1, origin)


class _CollateWithoutFutureInputs:
    """Dataloader collate function: stack the samples, then call hide_future_inputs()."""

    def __init__(self, collate_fn, unknown_idx: list):
        self.collate_fn = collate_fn
        self.unknown_idx = list(unknown_idx)

    def __call__(self, samples):
        batch = self.collate_fn(samples)
        hide_future_inputs(batch[0], self.unknown_idx)
        return batch


def without_future_inputs(dataloader):
    """Return `dataloader` changed so that the model is only given what a real forecast
    has (see hide_future_inputs).

    The validation and prediction dataloaders of pytorch-forecasting hand the model the
    REAL rows of the weeks it predicts ("teacher forcing"). For a measured week those
    include the water properties of the very cruise whose O2 is being predicted, and
    `O2_last_obs` is then the target itself. A real forecast has none of that: in the
    dashboard (forecast_from) the predicted weeks are copies of the last known row. This
    does the same for every batched validation / prediction, so that early stopping,
    checkpoint selection and every reported score judge genuine forecasts."""
    dataset = dataloader.dataset
    dataloader.collate_fn = _CollateWithoutFutureInputs(
        dataloader.collate_fn, _unknown_input_columns(dataset)
    )
    return dataloader


def _checkpoint_for_cpu(checkpoint_path: str):
    """Checkpoint as an in-memory file that loads on a machine WITHOUT a GPU.

    The loss/metric objects (torchmetrics) pickled in the hyperparameters remember the
    device they were trained on; moving the model to CPU then tries to allocate on CUDA
    ("Torch not compiled with CUDA enabled"). Reset that remembered device to CPU."""
    import io
    import torch

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    for value in ckpt.get("hyper_parameters", {}).values():
        if isinstance(value, torch.nn.Module):
            for module in value.modules():
                if hasattr(module, "_device"):
                    module._device = torch.device("cpu")
    buffer = io.BytesIO()
    torch.save(ckpt, buffer)
    buffer.seek(0)
    return buffer


def load_model(checkpoint_path: str):
    """Load a trained TFT checkpoint (our own files, so full unpickling is trusted).

    Works for GPU-trained checkpoints on CPU-only machines too (dashboard, local
    analysis); Trainer.predict moves the model to the GPU when one is available."""
    import torch
    from pytorch_forecasting import TemporalFusionTransformer

    source = checkpoint_path if torch.cuda.is_available() else _checkpoint_for_cpu(checkpoint_path)
    kwargs = dict(strict=False, map_location=torch.device("cpu"))
    try:
        model = TemporalFusionTransformer.load_from_checkpoint(source, weights_only=False, **kwargs)
    except TypeError:  # older Lightning without the weights_only argument
        if hasattr(source, "seek"):
            source.seek(0)
        model = TemporalFusionTransformer.load_from_checkpoint(source, **kwargs)
    model.eval()
    return model


def build_dataset_like_model(model, df: pd.DataFrame, min_prediction_idx: int | None = None) -> TimeSeriesDataSet:
    """TimeSeriesDataSet over `df` with the SAME features, encoders and scalers the model
    was trained with (stored in the checkpoint as `model.dataset_parameters`)."""
    kwargs = {}
    if min_prediction_idx is not None:
        kwargs["min_prediction_idx"] = int(min_prediction_idx)
    return TimeSeriesDataSet.from_parameters(
        model.dataset_parameters, df, predict=False, stop_randomization=True, **kwargs
    )


def predict_windows(
    model,
    df: pd.DataFrame,
    min_prediction_idx: int | None = None,
    batch_size: int = 256,
    teacher_forcing: bool = False,
) -> pd.DataFrame:
    """Forecast every window in `df`.

    Returns one row per (window, horizon) with columns
    Time_Idx, Date (target week), Origin_Date (last week the model could see), Horizon
    (1 = one week ahead), P10, P50, P90. Quantiles are sorted so P10 <= P50 <= P90.

    teacher_forcing=False (default): the model only gets the inputs of the forecast
    origin for the predicted weeks, exactly like a real forecast (without_future_inputs).
    With True the predicted weeks carry their real inputs, which flatters the scores;
    kept only to reproduce the numbers of earlier runs."""
    ds = build_dataset_like_model(model, df, min_prediction_idx)
    dl = ds.to_dataloader(train=False, batch_size=batch_size, num_workers=0)
    if not teacher_forcing:
        dl = without_future_inputs(dl)

    pred = model.predict(
        dl,
        mode="quantiles",
        return_x=True,
        trainer_kwargs=dict(logger=False, enable_progress_bar=False, enable_model_summary=False),
    )
    q = pred.output.detach().cpu().numpy()                     # (n, H, n_quantiles)
    q = np.sort(q, axis=-1)                                    # fix quantile crossing
    time_idx = pred.x["decoder_time_idx"].detach().cpu().numpy()   # (n, H)
    lengths = pred.x["decoder_lengths"].detach().cpu().numpy()     # (n,)
    enc_lengths = pred.x["encoder_lengths"].detach().cpu().numpy()  # (n,)

    n, horizon = time_idx.shape
    h = np.tile(np.arange(1, horizon + 1), n)
    valid = (h <= np.repeat(lengths, horizon))
    mid = q.shape[-1] // 2
    out = pd.DataFrame({
        "Time_Idx": time_idx.reshape(-1),
        "Horizon": h,
        "P10": q[..., 0].reshape(-1),
        "P50": q[..., mid].reshape(-1),
        "P90": q[..., -1].reshape(-1),
        "Encoder_Length": np.repeat(enc_lengths, horizon),
    })[valid]

    # After a data gap pytorch-forecasting builds several windows (encoder lengths
    # min..max) that forecast the same target week. Keep one forecast per
    # (target week, horizon): the one with the longest history, as used operationally.
    out = (out.sort_values("Encoder_Length", ascending=False, kind="stable")
              .drop_duplicates(["Time_Idx", "Horizon"]))

    # Map Time_Idx -> Date. Steps that fall in a gap (not a row of df) have no actual
    # week to compare against and are dropped.
    dates = df[["Time_Idx", "Date"]].drop_duplicates("Time_Idx")
    out = out.merge(dates, on="Time_Idx", how="inner")
    out["Date"] = pd.to_datetime(out["Date"])
    out["Origin_Date"] = out["Date"] - pd.to_timedelta(7 * out["Horizon"], unit="D")
    return out.sort_values(["Date", "Horizon"]).reset_index(drop=True)


def _climatology(obs: pd.DataFrame, half_window: int = CLIMATOLOGY_HALF_WINDOW_WEEKS) -> pd.Series:
    """Mean observed O2 per ISO week of year, pooled over +-half_window weeks (circular)."""
    week = obs["Date"].dt.isocalendar().week.astype(int).clip(upper=52).to_numpy()
    vals = obs[TARGET].to_numpy(float)
    clim = {}
    for w in range(1, 53):
        d = np.abs(week - w)
        d = np.minimum(d, 52 - d)
        sel = d <= half_window
        clim[w] = vals[sel].mean() if sel.any() else np.nan
    return pd.Series(clim)


def attach_truth_and_baselines(
    forecasts: pd.DataFrame,
    df: pd.DataFrame,
    val_start: pd.Timestamp,
) -> pd.DataFrame:
    """Add Actual, Observed, Split and the two reference forecasts every model must beat:

    Baseline_persistence  the last REAL O2 measurement at or before Origin_Date
                          (what you would forecast with no model at all)
    Baseline_climatology  mean observed O2 for that time of year, training period only
    Last_Obs_Date         date of that last measurement
    Weeks_since_last_measurement   age of that measurement in the PREDICTED week. With
                           roughly monthly cruises a "1 week ahead" forecast of a
                           measured week is usually based on a 3-6 week old measurement,
                           so this - not the horizon - says how far ahead a forecast is.

    Actual is the model's target column: with causal imputation it equals the real
    measurement on measured weeks (the only weeks that are scored) and the last measurement
    carried forward elsewhere. Actual_interp is the interpolated curve, for plots only."""
    cols = ["Time_Idx", TARGET] + [c for c in ("O2_observed", PLOT_COLUMN) if c in df.columns]
    t = forecasts.merge(df[cols], on="Time_Idx", how="left").rename(
        columns={TARGET: "Actual", PLOT_COLUMN: "Actual_interp"})
    if "O2_observed" in t.columns:
        t = t.rename(columns={"O2_observed": "Observed"})
        obs = df[df["O2_observed"] == 1][["Date", TARGET]]
    else:
        t["Observed"] = 1.0
        obs = df[["Date", TARGET]]
    obs = obs.assign(Date=pd.to_datetime(obs["Date"])).sort_values("Date")

    val_start = pd.Timestamp(val_start)
    t["Split"] = np.where(t["Date"] >= val_start, "validation", "training")

    # Persistence: last real measurement visible at the forecast origin
    t = t.sort_values("Origin_Date")
    last = pd.merge_asof(
        t[["Origin_Date"]].reset_index(),
        obs.rename(columns={"Date": "Obs_Date", TARGET: "Baseline_persistence"}),
        left_on="Origin_Date", right_on="Obs_Date", direction="backward",
    ).set_index("index")
    t["Baseline_persistence"] = last["Baseline_persistence"]
    t["Last_Obs_Date"] = last["Obs_Date"]
    t["Weeks_since_last_measurement"] = (
        (t["Date"] - t["Last_Obs_Date"]).dt.days / 7.0
    )

    # Climatology from training-period observations only (no peeking at validation)
    clim = _climatology(obs[obs["Date"] < val_start])
    week = t["Date"].dt.isocalendar().week.astype(int).clip(upper=52)
    t["Baseline_climatology"] = week.map(clim).to_numpy()

    return t.sort_values(["Date", "Horizon"]).reset_index(drop=True)


def forecast_from(model, df: pd.DataFrame, origin_date) -> dict | None:
    """Genuine forecast of the next `max_prediction_length` weeks after `origin_date`,
    using only rows up to origin_date.

    predict=True decodes the LAST max_prediction_length rows of the data it is given, so
    placeholder rows for the future weeks are appended first. Their known inputs
    (month_sin/cos) are computed from the date; unknown inputs and the target are not
    seen by the decoder and are just copied from the last row."""
    params = model.dataset_parameters
    horizon = int(params["max_prediction_length"])
    ctx = df[df["Date"] <= pd.Timestamp(origin_date)].sort_values("Date")
    if len(ctx) < int(params.get("min_encoder_length") or 1):
        return None

    last = ctx.iloc[-1]
    future = pd.DataFrame([last] * horizon).reset_index(drop=True)
    steps = np.arange(1, horizon + 1)
    future["Date"] = pd.Timestamp(last["Date"]) + pd.to_timedelta(7 * steps, unit="D")
    future["Time_Idx"] = int(last["Time_Idx"]) + steps
    future["month_sin"] = np.sin(2 * np.pi * future["Date"].dt.month / 12)
    future["month_cos"] = np.cos(2 * np.pi * future["Date"].dt.month / 12)
    data = pd.concat([ctx, future], ignore_index=True)
    data = data.astype({c: ctx[c].dtype for c in ctx.columns if c in data.columns})

    ds = TimeSeriesDataSet.from_parameters(params, data, predict=True, stop_randomization=True)
    pred = model.predict(
        ds.to_dataloader(train=False, batch_size=1, num_workers=0),
        mode="quantiles",
        trainer_kwargs=dict(logger=False, enable_progress_bar=False, enable_model_summary=False),
    )
    q = np.sort(pred.detach().cpu().numpy()[-1], axis=-1)   # (horizon, n_quantiles)
    return {
        "dates": pd.DatetimeIndex(future["Date"]),
        "p10": q[:, 0],
        "p50": q[:, q.shape[-1] // 2],
        "p90": q[:, -1],
        "forecast_from": pd.Timestamp(last["Date"]),
    }
