"""Stage II: learn to forecast in the frozen RewTime latent space."""

import csv
import math
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from rewtime.config import LATENT_STEPS, LOOKBACK, PATCH_LENGTH, TQNET_CYCLES
from rewtime.data.factory import make_loader
from rewtime.models.backbones import DLinear, FreTS, PatchTST, TQNet, iTransformer
from rewtime.training.metrics import metric
from rewtime.training.common import EarlyStopping, set_seed, visual


MODELS = {
    "TQNet": TQNet.Model,
    "FreTS": FreTS.Model,
    "iTransformer": iTransformer.Model,
    "PatchTST": PatchTST.Model,
    "DLinear": DLinear.Model,
}


def backbone_config(dataset_name, dataset, backbone, horizon):
    args = SimpleNamespace(
        seq_len=LOOKBACK // PATCH_LENGTH * LATENT_STEPS,
        pred_len=horizon // PATCH_LENGTH * LATENT_STEPS,
        label_len=0,
        enc_in=dataset.latent_dim,
        d_model=dataset.latent_dim,
        d_ff=dataset.ae_hidden_dim,
        dropout=0.1,
        e_layers=2,
        n_heads=4,
        factor=1,
        activation="gelu",
        embed="timeF",
        freq=dataset.frequency,
        moving_avg=25,
    )
    if backbone == "iTransformer":
        args.d_model, args.d_ff = 512, 2048
    elif backbone == "PatchTST":
        args.d_model, args.d_ff = 512, 1024
        args.n_heads = 8
        args.patch_len = args.patchtst_stride = 3 * LATENT_STEPS
    elif backbone == "FreTS":
        args.d_model, args.d_ff = (8, 16) if dataset_name == "Traffic" else (32, 64)
        args.channel_independence = 0
    elif backbone == "TQNet":
        args.d_model = 512
        args.dropout = 0.5
        args.model_type = "mlp"
        args.use_revin = 1
        args.tq_n_heads = 2
        args.tq_time_feature_index = 0
        args.tq_raw_cycle, args.cycle = TQNET_CYCLES[dataset_name]
        args.ae_patch_len = PATCH_LENGTH
        args.latent_k = LATENT_STEPS
    return args


def pool_time_marks(marks):
    """Match the forecaster's time features to the encoder's patch grid."""
    batch, length, features = marks.shape
    patches = length // PATCH_LENGTH
    marks = marks.reshape(batch, patches, PATCH_LENGTH, features)
    marks = marks.permute(0, 1, 3, 2).reshape(batch * patches, features, PATCH_LENGTH)
    marks = F.adaptive_avg_pool1d(marks, LATENT_STEPS)
    marks = marks.reshape(batch, patches, features, LATENT_STEPS).permute(0, 1, 3, 2)
    return marks.reshape(batch, patches * LATENT_STEPS, features)


def forecast_latents(backbone, inputs, input_marks, target_marks, latent_horizon):
    decoder_input = inputs.new_zeros(inputs.size(0), latent_horizon, inputs.size(-1))
    return backbone(inputs, input_marks, decoder_input, target_marks)[:, -latent_horizon:, :]


def evaluate(
    autoencoder, backbone, loader, latent_horizon, device, collect_predictions=False,
    plot_dir=None, visual_interval=20,
):
    backbone.eval()
    losses = []
    predictions, targets = [], []
    with torch.no_grad():
        for index, (history, future, history_marks, future_marks) in enumerate(loader):
            history, future = history.float().to(device), future.float().to(device)
            latent_history = autoencoder.encode_sequence(history)
            latent_prediction = forecast_latents(
                backbone,
                latent_history,
                pool_time_marks(history_marks.float().to(device)),
                pool_time_marks(future_marks.float().to(device)),
                latent_horizon,
            )
            forecast = autoencoder.decode_sequence(latent_prediction)
            if collect_predictions:
                predictions.append(forecast.cpu().numpy())
                targets.append(future.cpu().numpy())
                if plot_dir is not None and index % visual_interval == 0:
                    plot_dir.mkdir(parents=True, exist_ok=True)
                    past = history[0, :, -1].cpu().numpy()
                    observed = np.concatenate((past, targets[-1][0, :, -1]))
                    predicted = np.concatenate((past, predictions[-1][0, :, -1]))
                    visual(observed, predicted, plot_dir / f"{index}.pdf")
            else:
                losses.append(F.mse_loss(forecast, future).item())
    if collect_predictions:
        return metric(np.concatenate(predictions), np.concatenate(targets))
    return float(np.average(losses))


def train_forecaster(
    autoencoder_factory, dataset_name, dataset, dataset_root, backbone_name, horizon, seed,
    settings, ae_checkpoint, forecast_checkpoint, result_csv, device, num_workers,
    plot_dir=None, visual_interval=20,
):
    set_seed(seed)
    train_loader, val_loader, test_loader = [
        make_loader(
            dataset, dataset_root, split, LOOKBACK, horizon, dataset.forecast_stride,
            settings.batch_size, num_workers,
        )
        for split in ("train", "val", "test")
    ]

    autoencoder = autoencoder_factory().float().to(device)
    autoencoder.load_state_dict(torch.load(ae_checkpoint, map_location=device))
    autoencoder.requires_grad_(False).eval()

    args = backbone_config(dataset_name, dataset, backbone_name, horizon)
    backbone = MODELS[backbone_name](args).float().to(device)
    optimizer = torch.optim.Adam(backbone.parameters(), lr=settings.learning_rate)
    early_stopping = EarlyStopping(patience=settings.patience)
    forecast_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    train_steps = len(train_loader)
    accum_steps = settings.accum_steps

    for epoch in range(1, settings.epochs + 1):
        backbone.train()
        losses = []
        for index, (history, future, history_marks, future_marks) in enumerate(train_loader):
            if index % accum_steps == 0:
                optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                latent_history = autoencoder.encode_sequence(history.float().to(device))
                latent_target = autoencoder.encode_sequence(future.float().to(device))
                input_marks = pool_time_marks(history_marks.float().to(device))
                target_marks = pool_time_marks(future_marks.float().to(device))
            latent_prediction = forecast_latents(
                backbone, latent_history, input_marks, target_marks, args.pred_len,
            )
            loss = F.mse_loss(latent_prediction, latent_target)
            window_size = min(accum_steps, train_steps - (index // accum_steps) * accum_steps)
            (loss / window_size).backward()
            if (index + 1) % accum_steps == 0 or index + 1 == train_steps:
                optimizer.step()
            losses.append(loss.item())

        val_loss = evaluate(autoencoder, backbone, val_loader, args.pred_len, device)
        print(f"Epoch {epoch:03d}/{settings.epochs} | Latent MSE {np.average(losses):.7f} | Val MSE {val_loss:.7f}")
        early_stopping(val_loss, backbone, str(forecast_checkpoint.parent))
        if early_stopping.early_stop:
            break
        # Same epoch-end cosine update as the source forecasting scripts.
        rate = settings.learning_rate / 2 * (1 + math.cos(epoch / settings.epochs * math.pi))
        for group in optimizer.param_groups:
            group["lr"] = rate

    backbone.load_state_dict(torch.load(forecast_checkpoint, map_location=device))
    mae, mse, rmse, mape, mspe = evaluate(
        autoencoder, backbone, test_loader, args.pred_len, device, collect_predictions=True,
        plot_dir=plot_dir, visual_interval=visual_interval,
    )
    result_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not result_csv.exists() or result_csv.stat().st_size == 0
    with result_csv.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        if write_header:
            writer.writerow(("dataset", "backbone", "lookback", "horizon", "seed", "mse", "mae",
                             "rmse", "mape", "mspe"))
        writer.writerow((dataset_name, backbone_name, LOOKBACK, horizon, seed, mse, mae,
                         rmse, mape, mspe))
    print(f"Test MSE {mse:.7f} | Test MAE {mae:.7f}")

