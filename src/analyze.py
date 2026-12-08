"""Stage 8: Statistical aggregation and figure generation (`src/analyze.py`).

Reads `results/summary.csv` and `results/visits/*.npz` to compute cross-seed
statistics (mean ± std) and generate publication-ready figures in `figures/`:
    1. figures/agent_comparison.png
    2. figures/view_size_effect.png
    3. figures/heatmap_lstm.png
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.env.maze import WALL, maze_from_config

AGENTS_ORDER = ["basic", "stack", "lstm"]
AGENT_LABELS = {
    "basic": "Basic (PPO)",
    "stack": "Stack (4-Frame PPO)",
    "lstm": "LSTM (Recurrent PPO)",
}
AGENT_COLORS = {
    "basic": "#64748b",
    "stack": "#2563eb",
    "lstm": "#059669",
}


def load_config(config_path: Path) -> dict:
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def aggregate_metrics(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Group the 27 experiment rows into 9 (agent, view) pairs and compute mean/std."""
    candidate_metrics = [
        "success_rate",
        "steps_to_goal",
        "path_efficiency",
        "revisit_rate",
        "unique_cells_visited",
    ]
    metrics = [m for m in candidate_metrics if m in summary_df.columns]

    grouped = (
        summary_df.groupby(["agent", "view"], as_index=False)[metrics]
        .agg(["mean", "std"])
    )
    grouped.columns = [
        f"{col[0]}_{col[1]}" if col[1] else col[0] for col in grouped.columns
    ]
    for m in metrics:
        grouped[f"{m}_std"] = grouped[f"{m}_std"].fillna(0.0)
    return grouped


def plot_agent_comparison(agg_df: pd.DataFrame, out_path: Path) -> None:
    """Grouped bar chart (mean ± std) comparing basic, stack, and lstm across views."""
    views = sorted(agg_df["view"].unique())
    x = np.arange(len(views))
    width = 0.25

    plot_specs = [
        ("success_rate", "Success Rate (0.0 - 1.0)", "Test Success Rate", (0.0, 1.08)),
        ("path_efficiency", "Path Efficiency (Optimal / Steps)", "Path Efficiency (Solved)", (0.0, 1.08)),
    ]
    if "revisit_rate_mean" in agg_df.columns:
        plot_specs.append(
            ("revisit_rate", "Revisit Rate (Lower is Better)", "Cell Revisit Rate", None)
        )

    fig, axes = plt.subplots(1, len(plot_specs), figsize=(5.5 * len(plot_specs), 5.0), dpi=150)
    if len(plot_specs) == 1:
        axes = [axes]

    for ax, (metric, ylabel, title, ylim) in zip(axes, plot_specs):
        for idx, agent in enumerate(AGENTS_ORDER):
            sub = agg_df[agg_df["agent"] == agent].set_index("view").reindex(views)
            means = sub[f"{metric}_mean"].fillna(0.0).values
            stds = sub[f"{metric}_std"].fillna(0.0).values
            offset = (idx - 1) * width
            bars = ax.bar(
                x + offset,
                means,
                width,
                yerr=stds,
                capsize=4,
                label=AGENT_LABELS.get(agent, agent),
                color=AGENT_COLORS.get(agent),
                edgecolor="black",
                linewidth=0.6,
                alpha=0.9,
            )
            for bar, val in zip(bars, means):
                if val > 0:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + (0.015 if ylim else max(means) * 0.02),
                        f"{val:.2f}",
                        ha="center",
                        va="bottom",
                        fontsize=8,
                    )

        ax.set_xticks(x)
        ax.set_xticklabels([f"{v}x{v}" for v in views], fontsize=10)
        ax.set_xlabel("Field of View Size", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(title, fontsize=12, fontweight="bold")
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(frameon=True, fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_view_size_effect(agg_df: pd.DataFrame, out_path: Path) -> None:
    """Line plot with error bars showing how expanding partial visibility affects agents."""
    views = sorted(agg_df["view"].unique())

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)
    plot_specs = [
        ("success_rate", "Success Rate", "Effect of Visibility on Success Rate", (0.0, 1.08)),
        ("steps_to_goal", "Mean Steps to Goal (Lower is Better)", "Effect of Visibility on Steps to Goal", None),
    ]

    for ax, (metric, ylabel, title, ylim) in zip(axes, plot_specs):
        for agent in AGENTS_ORDER:
            sub = agg_df[agg_df["agent"] == agent].set_index("view").reindex(views)
            means = sub[f"{metric}_mean"].values
            stds = sub[f"{metric}_std"].values
            ax.errorbar(
                views,
                means,
                yerr=stds,
                marker="o",
                markersize=7,
                linewidth=2.2,
                capsize=4,
                label=AGENT_LABELS.get(agent, agent),
                color=AGENT_COLORS.get(agent),
            )

        ax.set_xticks(views)
        ax.set_xticklabels([f"{v}x{v}" for v in views], fontsize=10)
        ax.set_xlabel("Field of View Size", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(title, fontsize=12, fontweight="bold")
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(frameon=True, fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _select_best_lstm_visits(
    summary_df: pd.DataFrame, visits_dir: Path, preferred_view: int = 3
) -> Optional[tuple[Path, int, int]]:
    """Find the best LSTM run's saved .npz visitation file."""
    lstm_rows = summary_df[summary_df["agent"] == "lstm"].copy()
    if lstm_rows.empty:
        return None

    # Prioritize preferred_view (default 3x3 where memory effect is clearest), then highest success_rate
    lstm_rows["view_priority"] = (lstm_rows["view"] == preferred_view).astype(int)
    lstm_rows = lstm_rows.sort_values(
        by=["view_priority", "success_rate", "path_efficiency"],
        ascending=[False, False, False],
    )

    for _, row in lstm_rows.iterrows():
        v = int(row["view"])
        s = int(row["seed"])
        npz_path = visits_dir / f"lstm_v{v}_seed{s}.npz"
        if npz_path.exists():
            return npz_path, v, s
    return None


def plot_lstm_heatmap(
    config: dict,
    summary_df: pd.DataFrame,
    visits_dir: Path,
    out_path: Path,
    test_maze_seed: Optional[int] = None,
) -> None:
    """Plot 2D cell visitation-frequency heatmap from saved `results/visits/*.npz`."""
    selected = _select_best_lstm_visits(summary_df, visits_dir, preferred_view=3)
    if selected is None:
        print(f"[Warning] No LSTM .npz files found in {visits_dir}; skipping heatmap_lstm.png.")
        return

    npz_path, view_size, run_seed = selected
    data = np.load(npz_path)
    maze_seeds = data["maze_seeds"]
    solved = data["solved"]
    visit_counts = data["visit_counts"]

    # Pick requested test_maze_seed if available, otherwise pick a solved test maze with interesting exploration
     
    if test_maze_seed is not None and test_maze_seed in maze_seeds:
        ep_idx = int(np.where(maze_seeds == test_maze_seed)[0][0])
    else:
        solved_indices = np.where(solved)[0]
        if len(solved_indices) > 0:
            # Score solved episodes by maze complexity (shortest path length) & clean solving
            best_idx = solved_indices[0]
            best_score = -1.0
            for idx in solved_indices:
                mz = maze_from_config(int(maze_seeds[idx]), config)
                steps = int(visit_counts[idx].sum()) - 1
                 
                if steps > 0 and mz.shortest_path_length >= 14:
                    eff = mz.shortest_path_length / steps
                    score = mz.shortest_path_length * eff
                    if score > best_score:
                        best_score = score
                        best_idx = idx
            ep_idx = int(best_idx)
        else:
            ep_idx = 0

    chosen_maze_seed = int(maze_seeds[ep_idx])
    is_solved = bool(solved[ep_idx])
    visits = visit_counts[ep_idx]

    maze = maze_from_config(chosen_maze_seed, config)
    n = maze.grid_size

    fig, ax = plt.subplots(figsize=(6.8, 6.4), dpi=150)
    masked_visits = np.ma.masked_where(maze.grid == WALL, visits)

    cmap = plt.cm.YlOrRd.copy()
    cmap.set_bad(color="#1e293b")  # Dark slate for walls

    im = ax.imshow(masked_visits, cmap=cmap, interpolation="nearest", vmin=0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Cell Visitation Count", fontsize=10)

    sr, sc = maze.start
    gr, gc = maze.goal
    max_v = max(1, int(visits.max()))

    for r in range(n):
        for c in range(n):
            if maze.grid[r, c] == WALL:
                continue
            v_cnt = int(visits[r, c])
            if (r, c) == (sr, sc):
                label = f"S\n({v_cnt})"
            elif (r, c) == (gr, gc):
                label = f"G\n({v_cnt})"
            elif v_cnt > 0:
                label = str(v_cnt)
            else:
                continue
            text_color = "white" if v_cnt >= max(3, max_v * 0.65) else "black"
            ax.text(c, r, label, ha="center", va="center", fontsize=7, color=text_color, fontweight="bold")

    total_steps = int(visits.sum()) - 1  # Exclude initial start placement
    efficiency = (maze.shortest_path_length / total_steps) if (is_solved and total_steps > 0) else 0.0
    status = "SOLVED" if is_solved else "TIMEOUT"

    ax.set_title(
        f"LSTM Visitation Heatmap (lstm_v{view_size}_seed{run_seed} | Test Maze #{chosen_maze_seed})\n"
        f"Status: {status} | Steps: {total_steps} | Optimal: {maze.shortest_path_length} | Efficiency: {efficiency:.2f}",
        fontsize=10,
        fontweight="bold",
    )
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.tick_params(labelsize=7)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate test results and generate figures.")
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--test-seed", type=int, default=None, help="Optional test maze seed for LSTM heatmap.")
    args = parser.parse_args()

    config = load_config(args.config)
    paths = config.get("paths", {})

    summary_path = Path(paths.get("summary_csv", "results/summary.csv"))
    figures_dir = Path(paths.get("figures_dir", "figures"))
    visits_dir = summary_path.parent / "visits"
    figures_dir.mkdir(parents=True, exist_ok=True)

    if not summary_path.exists():
        raise FileNotFoundError(f"Summary file not found at {summary_path}.")

    summary_df = pd.read_csv(summary_path)
    agg_df = aggregate_metrics(summary_df)

    agg_out = summary_path.parent / "aggregated_summary.csv"
    agg_df.to_csv(agg_out, index=False)
    print("=== Aggregated Results (Mean ± Std across Seeds) ===")
    print(agg_df.to_string(index=False))
    print(f"\nSaved aggregated table to: {agg_out}")

    comp_path = figures_dir / "agent_comparison.png"
    view_path = figures_dir / "view_size_effect.png"
    heat_path = figures_dir / "heatmap_lstm.png"

    plot_agent_comparison(agg_df, comp_path)
    print(f"Generated: {comp_path}")

    plot_view_size_effect(agg_df, view_path)
    print(f"Generated: {view_path}")

    plot_lstm_heatmap(config, summary_df, visits_dir, heat_path, test_maze_seed=args.test_seed)
    if heat_path.exists():
        print(f"Generated: {heat_path}")


if __name__ == "__main__":
    main()