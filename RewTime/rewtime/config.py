"""Main-experiment settings for Sections 3 and 4.1."""

from dataclasses import dataclass


LOOKBACK = 720
HORIZONS = (96, 192, 336, 720)
SEEDS = (2021, 2022, 2023)
PATCH_LENGTH = 8
LATENT_STEPS = 3
BACKBONES = ("TQNet", "FreTS", "iTransformer", "PatchTST", "DLinear")


@dataclass(frozen=True)
class Dataset:
    csv: str
    loader: str
    channels: int
    latent_dim: int
    ae_hidden_dim: int
    frequency: str
    forecast_stride: int


DATASETS = {
    "ETTh1": Dataset("ETT-small/ETTh1.csv", "ETTh1", 7, 32, 64, "h", 1),
    "ETTh2": Dataset("ETT-small/ETTh2.csv", "ETTh2", 7, 64, 128, "h", 1),
    "ETTm1": Dataset("ETT-small/ETTm1.csv", "ETTm1", 7, 32, 64, "min", 1),
    "ETTm2": Dataset("ETT-small/ETTm2.csv", "ETTm2", 7, 64, 128, "min", 1),
    "Weather": Dataset("weather/weather.csv", "custom", 21, 128, 256, "min", 60),
    "Exchange": Dataset("exchange_rate/exchange_rate.csv", "custom", 8, 128, 256, "d", 60),
    "Traffic": Dataset("traffic/traffic.csv", "custom", 862, 1024, 2048, "h", 60),
}


@dataclass(frozen=True)
class Training:
    learning_rate: float
    batch_size: int
    patience: int
    epochs: int
    accum_steps: int = 1


# Settings from the dataset-specific JOINTK pretraining scripts.
PRETRAINING = {
    "ETTh1": Training(0.0005, 32, 25, 500),
    "ETTh2": Training(0.0005, 32, 25, 500),
    "ETTm1": Training(0.0005, 32, 25, 500),
    "ETTm2": Training(0.0003, 32, 25, 500),
    "Weather": Training(0.0001, 16, 15, 500),
    "Exchange": Training(0.0001, 16, 15, 500),
    "Traffic": Training(0.0001, 16, 15, 500),
}

FORECAST_LEARNING_RATES = {
    "ETTh1": 0.0003,
    "ETTh2": 0.0003,
    "ETTm1": 0.0003,
    "ETTm2": 0.0003,
    "Weather": 0.001,
    "Exchange": 0.001,
    "Traffic": 0.0005,
}

# Raw cycle and backbone cycle from the forecast scripts.
TQNET_CYCLES = {
    "ETTh1": (24, 9),
    "ETTh2": (24, 9),
    "ETTm1": (96, 36),
    "ETTm2": (96, 48),
    "Weather": (144, 54),
    "Exchange": (7, 3),
    "Traffic": (168, 63),
}


def forecast_training(dataset, backbone):
    batch_size = 32
    patience = 5 if dataset == "Traffic" else 10
    accum_steps = 1
    if dataset.startswith("ETT"):
        batch_size = {"DLinear": 256, "iTransformer": 256, "TQNet": 128,
                      "PatchTST": 128, "FreTS": 32}[backbone]
    elif dataset == "Traffic" and backbone in ("PatchTST", "FreTS"):
        batch_size = {"PatchTST": 2, "FreTS": 8}[backbone]
        accum_steps = 4
    return Training(FORECAST_LEARNING_RATES[dataset], batch_size, patience, 100, accum_steps)

