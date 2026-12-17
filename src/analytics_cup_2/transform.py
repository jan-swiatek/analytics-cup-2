from __future__ import annotations

import torch
from torch_geometric.transforms import BaseTransform

EDGE_TYPES = [
    ("home", "to", "home"),
    ("home", "to", "away"),
    ("home", "to", "ball"),
    ("away", "to", "home"),
    ("away", "to", "away"),
    ("away", "to", "ball"),
    ("ball", "to", "home"),
    ("ball", "to", "away")
]
EDGE_FEATURE_DIM = 11
_EDGE_DIMS = {"home": 2, "away": 2, "ball": 3}
_EPS = 1e-6


class EdgeFeatures(BaseTransform):
    def __init__(self):
        super().__init__()

    def forward(self, data):
        kinematics = {node_type: self._kinematics(x, _EDGE_DIMS[node_type]) for node_type, x in data.x_dict.items()}

        for src, _, dst in EDGE_TYPES:
            edge_index = data[src, "to", dst].edge_index
            data[src, "to", dst].edge_attr = self._edge_features(
                kinematics[src],
                kinematics[dst],
                edge_index,
            )

        return data

    @staticmethod
    def _kinematics(x, dim):
        pos, vel, acc = (x[:, i * dim : (i + 1) * dim] for i in range(3))

        if dim == 2:
            zero = torch.zeros((x.size(0), 1), dtype=x.dtype, device=x.device)
            pos, vel, acc = (torch.cat((part, zero), dim=-1) for part in (pos, vel, acc))

        return pos, vel, acc

    @staticmethod
    def _edge_features(src, dst, edge_index):
        s, d = edge_index

        src_pos, src_vel, src_acc = src
        dst_pos, dst_vel, dst_acc = dst

        d_pos = dst_pos[d] - src_pos[s]
        d_vel = dst_vel[d] - src_vel[s]
        d_acc = dst_acc[d] - src_acc[s]
        d_dist = d_pos.norm(dim=-1, keepdim=True)
        d_speed = d_vel.norm(dim=-1, keepdim=True)

        return torch.cat([d_pos, d_vel, d_acc, d_dist, d_speed], dim=-1)


__all__ = ["EDGE_FEATURE_DIM", "EDGE_TYPES", "EdgeFeatures"]
