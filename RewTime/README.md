# RewTime

This repository contains the two-stage RewTime implementation and the settings
for the **w/ RewTime** entries in Table 1 of *RewTime: Reweaving Time Series into
Forecastable Representations*.

## Project layout

```text
RewTime/
├── run.py                 # Command-line launcher
├── script/                # Linux launchers for the two stages
├── rewtime/
│   ├── cli.py              # Experiment selection and checkpoint paths
│   ├── config.py           # Paper settings
│   ├── data/               # Dataset loading and time features
│   ├── models/             # RewTime autoencoder, backbones, and shared layers
│   └── training/           # Pretraining, forecasting, and evaluation
├── dataset/                # Local benchmark files
├── checkpoints/            # Pretrained weights and forecast checkpoints
└── pyproject.toml          # Package metadata and dependencies
```

## Code map

| Paper | Code |
| --- | --- |
| §3.2, Eq. (1)–(2), reweaving and reconstruction | [rewtime/models/autoencoder.py](rewtime/models/autoencoder.py) · point-wise variable MLPs, residual temporal Conv1D, adaptive pooling, linear interpolation |
| §3.2, Eq. (3), reconstruction pretraining | [rewtime/training/pretrain.py](rewtime/training/pretrain.py) · stride-one input patches, L1 loss, Adam |
| §3.3, Eq. (4)–(7), latent forecasting | [rewtime/training/forecast.py](rewtime/training/forecast.py) · frozen encoder and decoder, MSE on future latent states, decoding and observation-space metrics |
| §4.1, main settings | [rewtime/config.py](rewtime/config.py) · datasets, dimensions, seeds, horizons, optimization settings |
| Experiment entry point | [run.py](run.py) · pretraining and forecasting |
| Datasets and backbones | [rewtime/data/](rewtime/data/) and [rewtime/models/backbones/](rewtime/models/backbones/) |

## Main settings

Both stages use Adam. The forecasting lookback is 720, the horizons are 96, 192,
336, and 720, and the seeds are 2021, 2022, and 2023. Every reweaving block
uses patch length P=8 and K=3 latent time steps. Forecasting uses non-overlapping
reweaving blocks within each input or target. The stride below controls the
spacing between forecasting windows in the dataset.

| Dataset | CSV relative to `dataset/` | Variables | Latent D | Forecast stride |
| --- | --- | ---: | ---: | ---: |
| ETTh1 | `ETT-small/ETTh1.csv` | 7 | 32 | 1 |
| ETTh2 | `ETT-small/ETTh2.csv` | 7 | 64 | 1 |
| ETTm1 | `ETT-small/ETTm1.csv` | 7 | 32 | 1 |
| ETTm2 | `ETT-small/ETTm2.csv` | 7 | 64 | 1 |
| Weather | `weather/weather.csv` | 21 | 128 | 60 |
| Exchange | `exchange_rate/exchange_rate.csv` | 8 | 128 | 60 |
| Traffic | `traffic/traffic.csv` | 862 | 1024 | 60 |

The data loaders retain the original split boundaries, scaling fitted on the
training split, and timestamp features. Stage I feeds a single P-step input
patch to the autoencoder. The inherited loader reserves a P-step target
window, which the reconstruction loss does not consume. Stage II uses decoded
validation MSE for early stopping and reports test MSE and MAE in the
standardized observation space. The archived Traffic DLinear script supplied
an individual-projection flag. The forecasting entry point constructed
DLinear with its default shared projection, which this release preserves.

Each dataset and seed has one pretrained checkpoint, reused by the five
backbones across all forecasting horizons. Read `rewtime/config.py` for the inherited
dataset-specific learning rates, batch sizes, patience, and TQNet cycle
lengths. The backbone code and reweaving parameter names retain their source
implementations. Checkpoint shapes must match P, K, D and the AE hidden size in
the current configuration.

## Commands

Install the package from the project root using Python 3.10 or later.

```bash
python -m pip install -e .
```

Place CSV files at the paths above. Either run pretraining or supply matching
weights at `checkpoints/pretrained/<dataset>/<seed>/checkpoint.pth`.

Run the main experiment sweep from the repository root.

```bash
python run.py pretrain
python run.py forecast
```

On Linux, `bash script/pretrain.sh` and `bash script/forecast.sh` run the same sweep.
Both scripts accept the same filters as `run.py`. The installed `rewtime` command
uses the current working directory for datasets, checkpoints, and results.

To select a single dataset, backbone, horizon and seed:

```bash
python run.py pretrain --dataset ETTh1 --seed 2021
python run.py forecast --dataset ETTh1 --backbone iTransformer --horizon 96 --seed 2021
```

Forecasts write one row per dataset, backbone, horizon, and seed to
`results/forecast.csv`. Table 1 uses the mean over the four horizons and three
seeds for each dataset and backbone. The stage II best checkpoints are under
`checkpoints/forecast/`. The optional `--save-visual` flag keeps the original
per-run test-forecast PDF output available.

