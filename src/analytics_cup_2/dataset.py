from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset as TorchDataset
from torch_geometric.data import HeteroData

from analytics_cup_2.raw import load_match_periods
from analytics_cup_2.transform import EDGE_TYPES


def torso_orientation(shoulders, has_shoulders, active):
    delta = shoulders[..., 1, :2] - shoulders[..., 0, :2]
    norm = np.linalg.norm(delta, axis=-1)
    valid = active & has_shoulders.all(-1) & np.isfinite(delta).all(-1) & (norm > 1e-3)
    orientation = np.zeros_like(delta, dtype=np.float32)
    orientation[valid] = np.stack((-delta[..., 1], delta[..., 0]), -1)[valid] / norm[valid, None]

    return orientation, valid


def cartesian(src, dst, drop_self=False):
    if src.size == 0 or dst.size == 0:
        return torch.empty((2, 0), dtype=torch.long)

    src, dst = np.repeat(src, dst.size), np.tile(dst, src.size)

    if drop_self:
        keep = src != dst
        src, dst = src[keep], dst[keep]

    return torch.from_numpy(np.stack((src, dst)).astype(np.int64))


def build_graphs(P, include_body_pose):
    features = {
        side: np.nan_to_num(
            np.concatenate((P[f"{side}_position"], P[f"{side}_velocity"], P[f"{side}_acceleration"]), -1),
            nan=0.0,
        )
        for side in ("home", "away")
    }

    ball_features = np.nan_to_num(
        np.concatenate((P["ball_position"], P["ball_velocity"], P["ball_acceleration"]), -1),
        nan=0.0,
    )

    active = {side: P[f"{side}_is_active"] for side in ("home", "away")}
    positions_valid = {side: np.isfinite(P[f"{side}_position"]).all(-1) for side in ("home", "away")}
    ball_valid = P["ball_is_alive"] & np.isfinite(P["ball_position"]).all(-1)

    targets = {}

    if include_body_pose:
        for side in ("home", "away"):
            targets[side] = torso_orientation(
                P[f"{side}_shoulders"],
                P[f"{side}_has_shoulders"],
                active[side],
            )

    graphs = []

    for t in range(P["T"]):
        graphs.append(build_graph(t, features, ball_features, active, positions_valid, ball_valid, targets))

    return graphs


def build_graph(t, features, ball_features, active, positions_valid, ball_valid, targets):
    active_players = {side: np.flatnonzero(active[side][t]) for side in ("home", "away")}
    ball = np.array([0]) if ball_valid[t] else np.empty(0, dtype=np.int64)

    data = HeteroData()

    for side in ("home", "away"):
        data[side].x = torch.from_numpy(features[side][t])
        data[side].active = torch.from_numpy(active[side][t])
        data[side].has_position = torch.from_numpy(positions_valid[side][t])

    data["ball"].x = torch.from_numpy(ball_features[t][None])
    data["ball"].is_alive = torch.tensor(bool(ball_valid[t]))

    if targets:
        for side in ("home", "away"):
            orientation, valid = targets[side]
            data[side].y = torch.from_numpy(orientation[t])
            data[side].has_target = torch.from_numpy(valid[t])

    indices = {"home": active_players["home"], "away": active_players["away"], "ball": ball}

    for src, _, dst in EDGE_TYPES:
        data[src, "to", dst].edge_index = cartesian(indices[src], indices[dst], drop_self=src == dst and src != "ball")

    return data


class Dataset(TorchDataset):
    def __init__(self, data_dir, match_ids, include_body_pose=False):
        if isinstance(match_ids, (int, str)):
            match_ids = [match_ids]

        data_dir = Path(data_dir)

        self.match_ids = [int(match_id) for match_id in match_ids]
        self.include_body_pose = include_body_pose
        self.graphs = {}
        self.index = []

        for match_id in self.match_ids:
            match_dir = data_dir / "matches" / str(match_id)
            periods = load_match_periods(match_dir, data_dir / "bodypose", include_body_pose)

            self.graphs[match_id] = {}

            for period in sorted(periods):
                graphs = build_graphs(periods[period], include_body_pose)

                self.graphs[match_id][period] = graphs
                self.index.extend((match_id, period, frame) for frame in range(len(graphs)))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        match_id, period, frame = self.index[idx]

        return self.graphs[match_id][period][frame]
