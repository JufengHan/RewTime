from pathlib import Path
from types import SimpleNamespace

from torch.utils.data import DataLoader

from rewtime.data.loaders import Dataset_Custom, Dataset_ETT_hour, Dataset_ETT_minute


LOADERS = {
    "ETTh1": Dataset_ETT_hour,
    "ETTh2": Dataset_ETT_hour,
    "ETTm1": Dataset_ETT_minute,
    "ETTm2": Dataset_ETT_minute,
    "custom": Dataset_Custom,
}


def make_loader(dataset, dataset_root, split, seq_len, pred_len, step, batch_size, num_workers):
    path = Path(dataset_root) / dataset.csv
    data = LOADERS[dataset.loader](
        args=SimpleNamespace(step=step),
        root_path=path.parent,
        data_path=path.name,
        flag=split,
        size=(seq_len, 0, pred_len),
        features="M",
        target="OT",
        timeenc=1,
        freq=dataset.frequency,
    )
    return DataLoader(
        data,
        batch_size=batch_size,
        shuffle=split != "test",
        num_workers=num_workers,
        drop_last=False,
    )

