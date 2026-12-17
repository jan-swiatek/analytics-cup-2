from __future__ import annotations

import lightning as L
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GATv2Conv, HeteroConv

from analytics_cup_2.transform import EDGE_FEATURE_DIM, EDGE_TYPES, EdgeFeatures


class OrientationModel(nn.Module):
    def __init__(self, hidden_channels) -> None:
        super().__init__()

        self.conv = HeteroConv(
            {
                edge_type: GATv2Conv(-1, hidden_channels, edge_dim=EDGE_FEATURE_DIM, add_self_loops=False)
                for edge_type in EDGE_TYPES
            },
            aggr="sum",
        )

        self.head = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, 2),
        )

    def forward(self, data) -> dict[str, torch.Tensor]:
        x = self.conv(data.x_dict, data.edge_index_dict, edge_attr_dict=data.edge_attr_dict)
        out = {side: self.head(x[side]) for side in ("home", "away")}

        return out


class OrientationLightning(L.LightningModule):
    def __init__(self, hidden_channels: int = 64, learning_rate: float = 1e-3, weight_decay: float = 1e-4) -> None:
        super().__init__()

        self.save_hyperparameters()
        self.model = OrientationModel(hidden_channels)
        self.transform = EdgeFeatures()

    def on_after_batch_transfer(self, batch, dataloader_idx):
        return self.transform(batch)

    def _metrics(self, batch):
        out = self.model(batch)
        total_loss = total_angle = 0.0
        count = 0

        for side in ("home", "away"):
            mask = batch[side].has_target
            n = int(mask.sum())

            if n == 0:
                continue

            cos = (F.normalize(out[side][mask], dim=-1) * batch[side].y[mask]).sum(-1).clamp(-1, 1)
            total_loss = total_loss + (1 - cos).sum()
            total_angle = total_angle + torch.rad2deg(torch.acos(cos)).sum()
            count += n

        if count == 0:
            return None, None, 0

        return total_loss / count, total_angle / count, count

    def training_step(self, batch, _):
        loss, _, count = self._metrics(batch)

        if loss is None:
            return None

        self.log("train_loss", loss, prog_bar=True, batch_size=count, on_step=False, on_epoch=True)

        return loss

    def validation_step(self, batch, _):
        loss, angle, count = self._metrics(batch)

        if loss is None:
            return

        self.log("val_loss", loss, prog_bar=True, batch_size=count, on_step=False, on_epoch=True)
        self.log("val_mae_deg", angle, prog_bar=True, batch_size=count, on_step=False, on_epoch=True)

        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(
            self.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.trainer.max_epochs)

        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }
