from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Wedge
from mplsoccer import Pitch

from analytics_cup_2.transform import EDGE_TYPES

SPEED_BINS = [0.0, 0.2, 1.0, 2.0, 4.0, 6.0, 8.0, np.inf]
SPEED_LABELS = ["0-0.2", "0.2-1", "1-2", "2-4", "4-6", "6-8", ">8"]

_PITCH = Pitch(
    pitch_type="custom",
    pitch_length=105,
    pitch_width=68,
    pitch_color="#fafafa",
    line_color="#bdbdbd",
    linewidth=1.0,
    goal_type="line",
)
_PITCH_OFFSET = np.array([_PITCH.dim.center_length, _PITCH.dim.center_width])
_FOV_RADIUS = 20.0
_FOV_HALF_ANGLE = 60.0
_PLAYER_COLORS = {"home": "#d62728", "away": "#1f77b4"}
_NODE_COLORS = {**_PLAYER_COLORS, "ball": "black"}
_NODE_TYPES = ("home", "away", "ball")
_EDGE_COLORS = {
    ("home", "to", "home"): "#d62728",
    ("home", "to", "away"): "#ff7f0e",
    ("home", "to", "ball"): "#8c6d31",
    ("away", "to", "home"): "#8c564b",
    ("away", "to", "away"): "#1f77b4",
    ("away", "to", "ball"): "#da8bc3",
    ("ball", "to", "home"): "#6b6b6b",
    ("ball", "to", "away"): "#9a9a9a",
}


def _to_pitch(position):
    return np.asarray(position, dtype=float) + _PITCH_OFFSET


def _style_error_axis(ax):
    ticks = np.arange(0, 181, 10)
    ax.set_xlim(0, 180)
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(int(tick)) if tick % 30 == 0 else "" for tick in ticks])


def _model_hiddens(df):
    return sorted(
        int(column.removeprefix("model_"))
        for column in df.columns
        if column.startswith("model_") and column.removeprefix("model_").isdigit()
    )


def _short_split(split):
    if "val: " in split:
        return f"val {split.rsplit('val: ', 1)[1]}"

    return split


def plot_baseline(df, name="Baseline", max_plot_speed=8.0):
    data = df.dropna(subset=["error_deg"])
    bins = np.arange(0, 181, 10)

    fig_error, ax = plt.subplots(figsize=(8, 4))
    ax.hist(
        data["error_deg"],
        bins=bins,
        weights=np.full(len(data), 100.0 / len(data)),
        color="#4c72b0",
        edgecolor="white",
    )
    ax.set(
        xlabel="Torso orientation error (deg)",
        ylabel="% of targets",
        title=f"{name} error distribution",
    )
    _style_error_axis(ax)
    ax.grid(alpha=0.3)

    fig_speed, ax = plt.subplots(figsize=(9, 5))
    colors = plt.get_cmap("tab10")

    for index, label in enumerate(SPEED_LABELS):
        values = data.loc[data["speed_bin"] == label, "error_deg"]

        if values.empty:
            continue

        ax.hist(
            values,
            bins=bins,
            weights=np.full(len(values), 100.0 / len(values)),
            histtype="step",
            linewidth=1.5,
            color=colors(index % 10),
            label=label,
        )

    ax.set(
        xlabel="Torso orientation error (deg)",
        ylabel="% within speed bin",
        title=f"{name} error by speed",
    )

    _style_error_axis(ax)

    ax.grid(alpha=0.3)
    ax.legend(title="speed (m/s)")

    fig_joint, ax = plt.subplots(figsize=(8, 5))
    shown = data[data["speed"] <= max_plot_speed]

    counts, x_edges, y_edges = np.histogram2d(
        shown["error_deg"],
        shown["speed"],
        bins=[bins, np.linspace(0, max_plot_speed, 33)],
    )

    mesh = ax.pcolormesh(
        x_edges,
        y_edges,
        (counts.T / len(shown)) * 100,
        cmap="Blues",
        shading="auto",
    )

    fig_joint.colorbar(mesh, ax=ax, label="% of targets")

    ax.set(
        xlabel="Torso orientation error (deg)",
        ylabel="Speed (m/s)",
        title=f"Speed vs {name.lower()} error",
    )
    ax.set_ylim(0, max_plot_speed)
    ax.set_yticks(np.arange(0, max_plot_speed + 1, 1))

    _style_error_axis(ax)

    return {"error": fig_error, "by_speed": fig_speed, "speed_vs_error": fig_joint}


def plot_learning_curves(epochs, name="Learning curves"):
    hiddens = sorted(epochs["hidden"].unique())
    splits = list(dict.fromkeys(epochs["split"]))
    colors = plt.get_cmap("tab20")

    fig, axes = plt.subplots(
        1,
        len(hiddens),
        figsize=(4.8 * len(hiddens), 3.4),
        sharey=True,
        squeeze=False,
    )

    for column, hidden in enumerate(hiddens):
        ax = axes[0, column]

        for position, split in enumerate(splits):
            panel = epochs[(epochs["hidden"] == hidden) & (epochs["split"] == split)].sort_values("epoch")

            if panel.empty:
                continue

            label = _short_split(split).removeprefix("val ")

            ax.plot(
                panel["epoch"],
                panel["train_loss"],
                color=colors(position % colors.N),
                label=f"train · {label}",
            )
            ax.plot(
                panel["epoch"],
                panel["val_loss"],
                color=colors((2 + position) % colors.N),
                label=f"val · {label}",
            )

        ax.set_title(f"hidden_channels={hidden}", fontsize=10)
        ax.set_xlabel("epoch")
        ax.legend(fontsize=6, framealpha=0.9, loc="upper right")
        ax.grid(alpha=0.3)

    axes[0, 0].set_ylabel("loss")

    fig.suptitle(name)
    fig.tight_layout()

    return fig


def plot_comparison(df, name="Model vs Baseline", thresholds=(15, 30, 45, 90)):
    panels = _model_hiddens(df)

    if not panels:
        return {}

    splits = list(dict.fromkeys(df["split"]))
    colors = plt.get_cmap("tab20")

    def prepare(hidden):
        model_col = f"model_{hidden}"
        data = df.dropna(subset=[model_col, "baseline"]).copy()
        methods = [(model_col, "Model"), ("baseline", "Baseline")]
        series = [
            (column, label, split, colors((2 * index + position) % colors.N))
            for index, (column, label) in enumerate(methods)
            for position, split in enumerate(splits)
        ]

        return data, series

    def series_label(label, split):
        return f"{label} · {_short_split(split)}"

    fig_dist, axes = plt.subplots(1, len(panels), figsize=(4.8 * len(panels), 3.6), sharey=True, squeeze=False)
    bins = np.arange(0, 181, 10)

    for ax, hidden in zip(axes[0], panels):
        data, series = prepare(hidden)

        for column, label, split, color in series:
            values = data.loc[data["split"] == split, column]

            if values.empty:
                continue

            ax.hist(
                values,
                bins=bins,
                weights=np.full(len(values), 100.0 / len(values)),
                histtype="step",
                fill=False,
                color=color,
                label=series_label(label, split),
            )

        _style_error_axis(ax)
        ax.set_title(f"hidden_channels={hidden}", fontsize=10)
        ax.set_xlabel("Torso orientation error (deg)")
        ax.legend(fontsize=6, framealpha=0.9, loc="upper right")
        ax.grid(alpha=0.3)

    axes[0, 0].set_ylabel("% of targets")
    fig_dist.suptitle(f"{name}: error distribution")
    fig_dist.tight_layout()

    method_cols = [f"model_{hidden}" for hidden in panels] + ["baseline"]
    by_speed_means = df.groupby("speed_bin", observed=True)[method_cols].mean()
    speed_top = max(10, 10 * int(np.ceil(np.nanmax(by_speed_means.to_numpy()) / 10)))
    x = np.arange(len(SPEED_LABELS))

    fig_speed, axes = plt.subplots(1, len(panels), figsize=(4.8 * len(panels), 3.6), sharey=True, sharex=True, squeeze=False)

    for ax, hidden in zip(axes[0], panels):
        data, series = prepare(hidden)
        width = 0.8 / len(series)

        for index, (column, label, split, color) in enumerate(series):
            values = data[data["split"] == split].groupby("speed_bin", observed=True)[column].mean().reindex(SPEED_LABELS)

            ax.bar(x + (index - (len(series) - 1) / 2) * width, values, width, label=series_label(label, split), color=color)

        ax.set_xticks(x, SPEED_LABELS)
        ax.set_ylim(0, speed_top)
        ax.set_title(f"hidden_channels={hidden}", fontsize=10)
        ax.set_xlabel("Speed bin (m/s)")
        ax.legend(fontsize=6, framealpha=0.9, loc="upper right")
        ax.grid(axis="y", alpha=0.3)

    axes[0, 0].set_yticks(np.arange(0, speed_top + 1, 10))
    axes[0, 0].set_ylabel("Mean angular error (deg)")
    fig_speed.suptitle(f"{name}: mean error by speed")
    fig_speed.tight_layout()

    fig_win, axes = plt.subplots(1, len(panels), figsize=(4.8 * len(panels), 3.6), sharey=True, sharex=True, squeeze=False)
    width = 0.8 / max(len(splits), 1)

    for ax, hidden in zip(axes[0], panels):
        model_col = f"model_{hidden}"
        data, _ = prepare(hidden)

        for index, split in enumerate(splits):
            part = data[data["split"] == split]
            wins = (
                part.assign(win=part[model_col] < part["baseline"]).groupby("speed_bin", observed=True)["win"].mean() * 100.0
            ).reindex(SPEED_LABELS)

            ax.bar(
                x + (index - (len(splits) - 1) / 2) * width,
                wins,
                width,
                label=f"Model wins · {_short_split(split)}",
                color=colors(index * len(splits) % colors.N),
            )

        ax.axhline(50, color="gray", linestyle="--", linewidth=1)
        ax.set_xticks(x, SPEED_LABELS)
        ax.set_ylim(0, 100)
        ax.set_title(f"hidden_channels={hidden}", fontsize=10)
        ax.set_xlabel("Speed bin (m/s)")
        ax.legend(fontsize=6, framealpha=0.9, loc="upper right")
        ax.grid(axis="y", alpha=0.3)

    axes[0, 0].set_yticks(np.arange(0, 101, 10))
    axes[0, 0].set_ylabel("Model wins (% of targets)")
    fig_win.suptitle(f"{name}: paired win rate by speed")
    fig_win.tight_layout()

    fig_threshold, axes = plt.subplots(
        1,
        len(panels),
        figsize=(4.8 * len(panels), 3.6),
        sharey=True,
        sharex=True,
        squeeze=False,
    )
    x_threshold = np.arange(len(thresholds))
    for ax, hidden in zip(axes[0], panels):
        data, series = prepare(hidden)
        width = 0.8 / len(series)
        for index, (column, label, split, color) in enumerate(series):
            part = data[data["split"] == split]
            values = [100.0 * (part[column] <= threshold).mean() for threshold in thresholds]
            ax.bar(
                x_threshold + (index - (len(series) - 1) / 2) * width,
                values,
                width,
                label=series_label(label, split),
                color=color,
            )
        ax.set_xticks(x_threshold, [f"<={threshold}°" for threshold in thresholds])
        ax.set_ylim(0, 100)
        ax.set_title(f"hidden_channels={hidden}", fontsize=10)
        ax.set_xlabel("Error threshold")
        ax.legend(fontsize=6, framealpha=0.9, loc="upper right")
        ax.grid(axis="y", alpha=0.3)
    axes[0, 0].set_yticks(np.arange(0, 101, 10))
    axes[0, 0].set_ylabel("% within threshold")
    fig_threshold.suptitle(f"{name}: accuracy thresholds")
    fig_threshold.tight_layout()

    paired = df.dropna(subset=["baseline"])
    fig_ablation, axes = plt.subplots(
        1,
        len(panels),
        figsize=(4.8 * len(panels), 3.6),
        sharey=True,
        sharex=True,
        squeeze=False,
    )
    for ax, hidden in zip(axes[0], panels):
        model_col = f"model_{hidden}"
        for position, split in enumerate(splits):
            group = paired[paired["split"] == split]
            baseline = group.groupby("speed_bin", observed=True)["baseline"].mean().reindex(SPEED_LABELS)
            curve = group.groupby("speed_bin", observed=True)[model_col].mean().reindex(SPEED_LABELS)
            ax.plot(
                x,
                baseline,
                color=colors(2 + position),
                linestyle="--",
                marker="x",
                label=f"Baseline · {_short_split(split)}",
            )
            ax.plot(
                x,
                curve,
                color=colors(position),
                marker="o",
                label=f"Model · {_short_split(split)}",
            )
        ax.set_xticks(x, SPEED_LABELS)
        ax.set_title(f"hidden_channels={hidden}", fontsize=10)
        ax.set_xlabel("Speed bin (m/s)")
        ax.legend(fontsize=6, framealpha=0.9, loc="upper right")
        ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel("Mean angular error (deg)")
    fig_ablation.suptitle(f"{name}: hidden size ablation")
    fig_ablation.tight_layout()

    return {
        "distribution": fig_dist,
        "by_speed": fig_speed,
        "win_rate": fig_win,
        "thresholds": fig_threshold,
        "ablation": fig_ablation,
    }


def _unit(vector):
    vector = np.asarray(vector, dtype=float)
    norm = np.linalg.norm(vector)
    if not np.isfinite(vector).all() or norm == 0:
        return None
    return vector / norm


def _player_series(values, player):
    values = np.asarray(values, dtype=float)
    return values[:, player] if values.ndim == 3 else values


def plot_animation(
    P,
    headings,
    side,
    player,
    *,
    game_id,
    baseline=None,
    frames=None,
    target=None,
    interval=100,
    fps=10,
    dpi=90,
    save_path=None,
):
    """Animate pitch panels for one or more heading sources.

    ``headings`` may be shaped ``(T, 2)`` for the selected player or
    ``(T, n_players, 2)`` for all players on ``side``. ``baseline``, when given,
    uses the same convention and adds a second panel. ``target``, when given,
    adds the reference torso arrow to every panel.
    """
    frames = np.arange(P["T"]) if frames is None else np.asarray(frames, dtype=int)
    sources = [("Model", _player_series(headings, player))]
    if baseline is not None:
        sources.append(("Baseline", _player_series(baseline, player)))
    target_series = None if target is None else _player_series(target, player)

    fig, axes = plt.subplots(
        1, len(sources), figsize=(8 * len(sources), 6), squeeze=False
    )
    axes = axes[0]
    clips = [
        Rectangle(
            (_PITCH.dim.left, _PITCH.dim.bottom),
            _PITCH.dim.length,
            _PITCH.dim.width,
            transform=ax.transData,
        )
        for ax in axes
    ]
    text_kwargs = {
        "va": "top",
        "fontsize": 9,
        "zorder": 10,
        "bbox": {"facecolor": "#fafafa", "edgecolor": "none", "alpha": 0.75, "pad": 1},
    }

    def draw(ax, clip, title, heading_series, frame):
        ax.clear()
        _PITCH.draw(ax=ax)
        if len(sources) > 1:
            ax.set_title(title, fontsize=10)
        label_y = _PITCH.dim.bottom + _PITCH.dim.width - 1.5
        ax.text(_PITCH.dim.left + 1.5, label_y, f"game_id: {game_id}", ha="left", **text_kwargs)
        ax.text(
            _PITCH.dim.left + _PITCH.dim.length - 1.5,
            label_y,
            f"frame_id: {frame}",
            ha="right",
            **text_kwargs,
        )
        center = _to_pitch(P[f"{side}_position"][frame, player, :2])
        heading = _unit(heading_series[frame])

        if np.isfinite(center).all():
            if heading is not None:
                theta = np.degrees(np.arctan2(heading[1], heading[0]))
                fov = Wedge(
                    center,
                    _FOV_RADIUS,
                    theta - _FOV_HALF_ANGLE,
                    theta + _FOV_HALF_ANGLE,
                    facecolor="#bdbdbd",
                    edgecolor="none",
                    alpha=1.0,
                    zorder=2,
                )
                fov.set_clip_path(clip)
                ax.add_patch(fov)

            if target_series is not None:
                true_heading = _unit(target_series[frame])
                if true_heading is not None:
                    ax.annotate(
                        "",
                        xy=center + 5.5 * true_heading,
                        xytext=center,
                        arrowprops={"arrowstyle": "->", "color": "black", "lw": 1.6},
                        zorder=6,
                    )

        for player_side, color in _PLAYER_COLORS.items():
            positions = _to_pitch(P[f"{player_side}_position"][frame, :, :2])
            active = P[f"{player_side}_is_active"][frame].astype(bool)
            keep = active & np.isfinite(positions).all(axis=1)
            ax.scatter(
                positions[keep, 0],
                positions[keep, 1],
                s=50,
                c=color,
                edgecolors="white",
                linewidths=0.5,
                zorder=4,
            )

        if np.isfinite(center).all():
            ax.scatter(
                [center[0]],
                [center[1]],
                s=110,
                c=_PLAYER_COLORS[side],
                edgecolors="black",
                linewidths=1.4,
                zorder=5,
            )

        ball = P["ball_position"][frame, :2]
        if P["ball_is_alive"][frame] and np.isfinite(ball).all():
            ball = _to_pitch(ball)
            ax.scatter(
                [ball[0]],
                [ball[1]],
                s=30,
                c="black",
                edgecolors="white",
                linewidths=0.6,
                zorder=7,
            )

    def update(frame_number):
        frame = int(frames[frame_number])
        for ax, clip, (title, heading_series) in zip(axes, clips, sources):
            draw(ax, clip, title, heading_series, frame)
        return list(axes)

    animation = FuncAnimation(
        fig,
        update,
        frames=len(frames),
        interval=interval,
        repeat=False,
    )
    if save_path is not None:
        animation.save(save_path, writer=PillowWriter(fps=fps), dpi=dpi)
    return animation


def _parse_node_id(node_id, data):
    if isinstance(node_id, str):
        if ":" in node_id:
            node_type, index_text = node_id.split(":", 1)
            index = int(index_text)
        else:
            node_type, index = node_id, 0
    else:
        try:
            node_type, index = node_id
        except (TypeError, ValueError) as error:
            raise ValueError("node_id must be 'type:index', 'ball', or (type, index)") from error
        index = int(index)

    if node_type not in data.node_types:
        raise ValueError(f"Unknown node type: {node_type}")
    count = data[node_type].x.shape[0]
    if not 0 <= index < count:
        raise ValueError(f"node_id ({node_type}, {index}) is out of range; {count} nodes")
    return node_type, index


def _node_positions(data):
    positions = {}
    for node_type in data.node_types:
        x = data[node_type].x
        if hasattr(x, "detach"):
            x = x.detach().cpu().numpy()
        else:
            x = np.asarray(x)
        positions[node_type] = _to_pitch(x[:, :2])
    return positions


def _select_graph_edges(data, target):
    selected = {}
    included = None if target is None else {target}
    for edge_type in EDGE_TYPES:
        edge_index = data.edge_index_dict.get(edge_type)
        if edge_index is None:
            continue
        edge_index = edge_index.detach().cpu().numpy()
        if edge_index.shape[1] == 0:
            continue

        if target is None:
            selected[edge_type] = edge_index
            continue

        node_type, index = target
        src_type, _, dst_type = edge_type
        src_index, dst_index = edge_index
        mask = np.zeros(edge_index.shape[1], dtype=bool)
        if src_type == node_type:
            mask |= src_index == index
        if dst_type == node_type:
            mask |= dst_index == index
        if not mask.any():
            continue

        selected_edges = edge_index[:, mask]
        selected[edge_type] = selected_edges
        for node in src_index[mask]:
            included.add((src_type, int(node)))
        for node in dst_index[mask]:
            included.add((dst_type, int(node)))

    return selected, included


def plot_graph(data, node_id=None, *, title="Heterogeneous graph", figsize=(10, 6)):
    """Plot a heterogeneous graph on the pitch.

    By default every node and edge is drawn. Pass ``node_id`` as
    ``'home:2'``, ``'away:1'``, ``'ball'``, or ``('home', 2)`` to draw only
    that node's neighborhood.
    """
    target = None if node_id is None else _parse_node_id(node_id, data)
    positions = _node_positions(data)
    selected_edges, included = _select_graph_edges(data, target)

    fig, ax = plt.subplots(figsize=figsize)
    _PITCH.draw(ax=ax)

    for edge_type, edge_index in selected_edges.items():
        src_type, _, dst_type = edge_type
        start = positions[src_type][edge_index[0]]
        end = positions[dst_type][edge_index[1]]
        segments = np.stack((start, end), axis=1)
        segments = segments[np.isfinite(segments).all(axis=(1, 2))]
        if segments.size == 0:
            continue
        ax.add_collection(
            LineCollection(
                segments,
                colors=_EDGE_COLORS.get(edge_type, "#999999"),
                linewidths=0.8,
                alpha=0.35,
                zorder=1,
            )
        )

    node_groups = {node_type: np.arange(len(positions[node_type])) for node_type in data.node_types}
    if target is not None:
        node_groups = {}
        for node_type, index in sorted(
            included,
            key=lambda item: (_NODE_TYPES.index(item[0]), item[1]),
        ):
            node_groups.setdefault(node_type, []).append(index)

    for node_type, indices in node_groups.items():
        indices = np.asarray(indices, dtype=int)
        coords = positions[node_type][indices]
        keep = np.isfinite(coords).all(axis=1)
        ax.scatter(
            coords[keep, 0],
            coords[keep, 1],
            s=30 if node_type == "ball" else 55,
            c=_NODE_COLORS[node_type],
            edgecolors="white",
            linewidths=0.6,
            zorder=4,
        )

    if target is not None:
        coords = positions[target[0]][target[1]]
        if np.isfinite(coords).all():
            ax.scatter(
                [coords[0]],
                [coords[1]],
                s=120,
                c=_NODE_COLORS[target[0]],
                edgecolors="black",
                linewidths=1.5,
                zorder=6,
            )

    node_handles = []
    if target is None:
        shown_node_types = _NODE_TYPES
    else:
        shown_node_types = [node_type for node_type in _NODE_TYPES if any(node == node_type for node, _ in included)]
    for node_type in shown_node_types:
        node_handles.append(
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="",
                color="none",
                markerfacecolor=_NODE_COLORS[node_type],
                markeredgecolor="white",
                markersize=7,
                label=node_type,
            )
        )

    edge_handles = []
    for edge_type in EDGE_TYPES:
        edge_index = selected_edges.get(edge_type)
        if edge_index is not None and edge_index.shape[1] > 0:
            edge_handles.append(
                Line2D(
                    [0],
                    [0],
                    color=_EDGE_COLORS.get(edge_type, "#999999"),
                    linewidth=1.5,
                    label=f"{edge_type[0]} → {edge_type[2]}",
                )
            )

    if node_handles:
        node_legend = ax.legend(
            handles=node_handles,
            loc="upper left",
            bbox_to_anchor=(1.02, 1),
            fontsize=7,
            frameon=False,
        )
        ax.add_artist(node_legend)
    if edge_handles:
        ax.legend(
            handles=edge_handles,
            loc="lower left",
            bbox_to_anchor=(1.02, 0),
            fontsize=7,
            frameon=False,
        )

    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    return fig


__all__ = [
    "SPEED_LABELS",
    "plot_animation",
    "plot_baseline",
    "plot_comparison",
    "plot_graph",
    "plot_learning_curves",
]
