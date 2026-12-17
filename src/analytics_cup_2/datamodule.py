from __future__ import annotations

from pathlib import Path

import lightning as L
from torch_geometric.loader import DataLoader

from analytics_cup_2.dataset import Dataset


class OrientationDataModule(L.LightningDataModule):
    def __init__(
        self,
        train_match: list[int],
        val_match: list[int],
        data_dir: str = "data/raw",
        batch_size: int = 256,
        num_workers: int = 0,
    ) -> None:
        super().__init__()

        if not train_match or not val_match:
            raise ValueError("train_match and val_match must be explicitly passed")

        self.data_dir = data_dir
        self.train_match = train_match
        self.val_match = val_match
        self.batch_size = batch_size
        self.num_workers = num_workers

    def setup(self, stage: str) -> None:
        data_dir = Path(self.data_dir)
        self.train_dataset = Dataset(data_dir, self.train_match, include_body_pose=True)
        self.val_dataset = Dataset(data_dir, self.val_match, include_body_pose=True)

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
        )
