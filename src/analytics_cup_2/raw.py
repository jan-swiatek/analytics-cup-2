from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

FPS = 10


def pose_shoulders(player):
    joints = player.get("joints")

    if not joints:
        return None

    values = np.full((2, 3), np.nan, np.float32)
    valid = np.zeros(2, bool)

    for i, name in enumerate(("lShoulder", "rShoulder")):
        joint = joints.get(name)

        if joint is not None and joint.get("xyz") is not None:
            values[i] = joint["xyz"]
            valid[i] = True

    return values, valid


def make_periods(match, home_players, away_players):
    periods = {}

    for mp in match["match_periods"]:
        p, start, end = mp["period"], mp["start_frame"], mp["end_frame"]
        T = end - start + 1
        P = {
            "period": p,
            "start": start,
            "end": end,
            "T": T,
            "ball_position": np.full((T, 3), np.nan, np.float32),
            "ball_is_alive": np.zeros(T, bool),
        }

        for side, roster in (("home", home_players), ("away", away_players)):
            n = len(roster)
            P[f"{side}_position"] = np.full((T, n, 2), np.nan, np.float32)
            P[f"{side}_is_active"] = np.zeros((T, n), bool)
            P[f"{side}_shoulders"] = np.full((T, n, 2, 3), np.nan, np.float32)
            P[f"{side}_has_shoulders"] = np.zeros((T, n, 2), bool)

        periods[p] = P

    return periods


def fill_active(periods, home_players, away_players):
    for P in periods.values():
        for side, roster in (("home", home_players), ("away", away_players)):
            for i, player in enumerate(roster):
                for entry in player["playing_time"].get("by_period") or []:
                    if entry["name"] != f"period_{P['period']}":
                        continue

                    start = max(entry["start_frame"], P["start"])
                    end = min(entry["end_frame"], P["end"])

                    if end >= start:
                        P[f"{side}_is_active"][start - P["start"] : end - P["start"] + 1, i] = True


def read_phases(path):
    return pd.read_csv(path, usecols=["frame_start", "frame_end", "period"])


def fill_phases(periods, phases):
    for P in periods.values():
        rows = phases[phases.period == P["period"]]

        for start, end in zip(rows.frame_start, rows.frame_end):
            start = max(int(start), P["start"])
            end = min(int(end), P["end"] + 1)

            if end > start:
                P["ball_is_alive"][start - P["start"] : end - P["start"]] = True


def fill_tracking(periods, path, home_index, away_index):
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            P = periods.get(d["period"])

            if P is None:
                continue

            t = d["frame"] - P["start"]

            if not 0 <= t < P["T"]:
                continue

            ball = d["ball_data"]

            if ball["x"] is not None:
                z = ball["z"] if ball["z"] is not None else np.nan
                P["ball_position"][t] = (ball["x"], ball["y"], z)

            for player in d["player_data"]:
                pid = player["player_id"]

                if pid in home_index:
                    side, i = "home", home_index[pid]

                elif pid in away_index:
                    side, i = "away", away_index[pid]

                else:
                    continue

                if player["x"] is not None and player["y"] is not None:
                    P[f"{side}_position"][t, i] = (player["x"], player["y"])


def add_derivatives(periods):
    for P in periods.values():
        for side in ("home", "away"):
            position = P[f"{side}_position"]
            velocity = (np.gradient(position, axis=0) * FPS).astype(np.float32)
            acceleration = (np.gradient(velocity, axis=0) * FPS).astype(np.float32)
            P[f"{side}_velocity"] = velocity
            P[f"{side}_acceleration"] = acceleration

        position = P["ball_position"]
        velocity = (np.gradient(position, axis=0) * FPS).astype(np.float32)
        acceleration = (np.gradient(velocity, axis=0) * FPS).astype(np.float32)
        P["ball_velocity"] = velocity
        P["ball_acceleration"] = acceleration


def fill_pose(periods, path, player_side_pos):
    with zipfile.ZipFile(path) as zf:
        member = next(n for n in zf.namelist() if n.endswith(".jsonl") and "__MACOSX" not in n)

        with zf.open(member) as f:
            previous = None

            for line in f:
                d = json.loads(line)
                pf, pp = d["frame"], d["period"]
                P = periods.get(pp)

                if P is None:
                    previous = None

                    continue

                data = {}

                for player in d["player_data"]:
                    pid = player["player_id"]

                    if pid not in player_side_pos:
                        continue

                    shoulders = pose_shoulders(player)

                    if shoulders is not None:
                        data[pid] = shoulders

                remainder = pf % 5

                if remainder == 0:
                    tf = 2 * (pf // 5)

                    if P["start"] <= tf <= P["end"]:
                        t = tf - P["start"]

                        for pid, (values, valid) in data.items():
                            side, i = player_side_pos[pid]
                            P[f"{side}_shoulders"][t, i] = values
                            P[f"{side}_has_shoulders"][t, i] = valid

                    previous = None

                elif remainder == 2:
                    previous = (pf, pp, data)

                elif remainder == 3:
                    if previous is not None and previous[0] == pf - 1 and previous[1] == pp:
                        previous_data = previous[2]
                        tf = (2 * pf - 1) // 5

                        if P["start"] <= tf <= P["end"]:
                            t = tf - P["start"]

                            for pid, (values, valid) in data.items():
                                if pid not in previous_data:
                                    continue

                                old_values, old_valid = previous_data[pid]
                                both = valid & old_valid

                                if both.any():
                                    out = np.full((2, 3), np.nan, np.float32)
                                    out[both] = (values[both] + old_values[both]) / 2
                                    side, i = player_side_pos[pid]
                                    P[f"{side}_shoulders"][t, i] = out
                                    P[f"{side}_has_shoulders"][t, i] = both
                    previous = None

                else:
                    previous = None


def load_match_periods(match_dir, bodypose_dir, include_body_pose=True):
    game_id = match_dir.name
    match = json.loads((match_dir / f"{game_id}_match.json").read_text())

    home_team_id = match["home_team"]["id"]
    away_team_id = match["away_team"]["id"]

    home_players = sorted((p for p in match["players"] if p["team_id"] == home_team_id), key=lambda p: p["id"])
    away_players = sorted((p for p in match["players"] if p["team_id"] == away_team_id), key=lambda p: p["id"])

    home_index = {p["id"]: i for i, p in enumerate(home_players)}
    away_index = {p["id"]: i for i, p in enumerate(away_players)}

    player_side_pos = {pid: ("home", i) for pid, i in home_index.items()}
    player_side_pos.update({pid: ("away", i) for pid, i in away_index.items()})

    periods = make_periods(match, home_players, away_players)

    fill_active(periods, home_players, away_players)
    fill_phases(periods, read_phases(match_dir / f"{game_id}_phases_of_play.csv"))
    fill_tracking(periods, match_dir / f"{game_id}_tracking_extrapolated.jsonl", home_index, away_index)

    if include_body_pose:
        pose_path = Path(bodypose_dir) / f"{game_id}.jsonl.zip"

        if pose_path.exists():
            fill_pose(periods, pose_path, player_side_pos)

    add_derivatives(periods)

    return periods
