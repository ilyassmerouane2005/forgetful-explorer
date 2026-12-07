"""Evaluate trained agents on the TEST mazes.
What it does, per config:
1. Loads configs/base.yaml + the experiment file (same loader/validation as train.py).
2. Loads the BEST-validation checkpoint  <models_dir>/<run_id>.zip
       (evaluation.use_checkpoint in base.yaml; override with --checkpoint final).
3. Runs ONE episode (policy mode: evaluation.deterministic) on each of the 100 test mazes (20000-20099),
       in fixed order, with the SAME wrapping as training:
       VecFrameStack for "stack"; lstm_states / episode_starts for "lstm"
       (hidden state starts empty and is reset at every maze boundary).
4. Computes the exploration metrics by REPLAYING the recorded actions on the
       maze (the env only exposes the set of visited cells, not visit counts),
       and cross-checks the replay against the env's own info values.
5. Writes ONE row to results/summary.csv and 100 rows to results/episodes.csv.
       A row with the same (agent, view, seed) is replaced, never duplicated.
6. Saves per-cell visit counts to results/visits/<run_id>.npz (used later by
       analyze.py for heatmap_lstm.png). Disable with --no-visits.

Metric definitions:
    success_rate          solved / episodes
    steps_to_goal         mean steps over SOLVED episodes (NaN if none)
    path_efficiency       mean(shortest_path_length / steps) over SOLVED episodes (NaN if none)
    revisit_rate          mean over ALL episodes of
                              (moves landing on an already-visited cell) / (total steps)
                          A wall bump leaves the agent in place; it is NOT a move, so it is
                          not counted as a revisit (it is reported separately as wall_hits).
    unique_cells_visited  mean number of distinct cells visited per episode, over ALL episodes

Run evaluations sequentially: the two CSVs are shared files.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from stable_baselines3.common.utils import set_random_seed  # noqa: E402

from src.agents import AGENT_NAMES, is_recurrent, load_agent  # noqa: E402
from src.env.maze import DIRS, FLOOR, maze_from_config, split_seeds  # noqa: E402
from src.env.maze_env import MazeEnv  # noqa: E402
from src.train import _resolve, load_config, run_id_of, validate_config  # noqa: E402

KEY = ["agent", "view", "seed"]
SUMMARY_COLUMNS = [
    "agent", "view", "seed",
    "success_rate", "steps_to_goal", "path_efficiency", "revisit_rate", "unique_cells_visited",
]
EPISODE_COLUMNS = [
    "agent", "view", "seed", "maze_seed",
    "solved", "steps", "shortest_path_length", "revisit_rate", "unique_cells",
    "wall_hits",  # extra column (not in the design table): useful to diagnose bumping
]


# ----------------------------------------------------------------------------- paths

def checkpoint_path(cfg: dict, which: str) -> Path:
    """runs/models/<run_id>.zip (best) or <run_id>_final.zip (final)."""
    if which not in ("best", "final"):
        raise ValueError(f"checkpoint must be 'best' or 'final', got {which!r}")
    models_dir = _resolve(cfg["paths"]["models_dir"])
    suffix = "" if which == "best" else "_final"
    return models_dir / f"{run_id_of(cfg)}{suffix}.zip"


# ----------------------------------------------------------------------------- replay

def replay_episode(cfg: dict, maze_seed: int, actions: list[int]) -> dict[str, Any]:
    """Re-run the recorded actions on the maze to get exact exploration statistics.

    Uses the same movement rule as MazeEnv.step: a move succeeds only onto an
    in-bounds FLOOR cell, otherwise the agent stays put (wall bump).
    Visit counts: +1 on the start cell and +1 every time a move ENTERS a cell.
    """
    maze = maze_from_config(maze_seed, cfg)
    n = maze.grid_size
    pos = maze.start
    visited = {pos}
    counts = np.zeros((n, n), dtype=np.uint16)
    counts[pos] += 1
    revisit_moves = 0
    wall_hits = 0
    for a in actions:
        dr, dc = DIRS[int(a)]
        nr, nc = pos[0] + dr, pos[1] + dc
        if 0 <= nr < n and 0 <= nc < n and maze.grid[nr, nc] == FLOOR:
            pos = (nr, nc)
            if pos in visited:
                revisit_moves += 1
            else:
                visited.add(pos)
            counts[pos] += 1
        else:
            wall_hits += 1
    return {
        "maze": maze,
        "final_pos": pos,
        "unique_cells": len(visited),
        "revisit_moves": revisit_moves,
        "wall_hits": wall_hits,
        "counts": counts,
    }


def _episode_record(cfg: dict, info: dict, actions: list[int]) -> tuple[dict[str, Any], np.ndarray]:
    """Build one episodes.csv row (+ visit-count grid) from the final info dict and the actions."""
    maze_seed = int(info["seed"])
    steps = int(info["steps"])
    solved = bool(info["is_success"])
    shortest = int(info["shortest_path_length"])

    rp = replay_episode(cfg, maze_seed, actions)

    # Cross-checks: the replay must agree with the environment, otherwise a metric is wrong.
    problems = []
    if len(actions) != steps:
        problems.append(f"recorded {len(actions)} actions but env says steps={steps}")
    if rp["unique_cells"] != int(info["unique_visited"]):
        problems.append(f"replay unique cells {rp['unique_cells']} != env {info['unique_visited']}")
    if rp["wall_hits"] != int(info["wall_hits"]):
        problems.append(f"replay wall hits {rp['wall_hits']} != env {info['wall_hits']}")
    if (rp["final_pos"] == rp["maze"].goal) != solved:
        problems.append("replay final position disagrees with is_success")
    if shortest != rp["maze"].shortest_path_length:
        problems.append("shortest_path_length differs between env info and maze")
    if solved and shortest > steps:
        problems.append(f"solved in {steps} steps but shortest path is {shortest} (efficiency > 1)")
    if problems:
        raise RuntimeError(f"maze {maze_seed}: " + "; ".join(problems))

    row = {
        "maze_seed": maze_seed,
        "solved": int(solved),
        "steps": steps,
        "shortest_path_length": shortest,
        "revisit_rate": rp["revisit_moves"] / steps if steps > 0 else 0.0,
        "unique_cells": rp["unique_cells"],
        "wall_hits": rp["wall_hits"],
    }
    return row, rp["counts"]


# ----------------------------------------------------------------------------- rollout

def run_test_episodes(cfg: dict, checkpoint: Path, n_mazes: Optional[int] = None):
    """Run the checkpoint once on each test maze (fixed order).

    Returns (episodes_df, visit_counts) where episodes_df has EPISODE_COLUMNS
    and visit_counts has shape (n_mazes, grid, grid).
    """
    name, view = cfg["agent"], int(cfg["view"])
    deterministic = bool(cfg["evaluation"]["deterministic"])
    expected = list(split_seeds(cfg, "test"))
    if n_mazes is not None:
        if not 1 <= n_mazes <= len(expected):
            raise ValueError(f"--n-mazes must be in 1..{len(expected)}, got {n_mazes}")
        expected = expected[:n_mazes]

    # load_agent wraps the env itself (VecFrameStack for "stack"), so pass the RAW env.
    # Do NOT pre-wrap it, or the stack agent would get 8 frames.
    set_random_seed(int(cfg["seed"]))  # reproducible action sampling when deterministic is false
    raw_env = MazeEnv(cfg, split="test", view_size=view)  # test split = fixed sequential order
    model = load_agent(name, str(checkpoint), raw_env, device=str(cfg["ppo"]["device"]))
    vec_env = model.get_env()  # the wrapped env the model was trained with
    recurrent = is_recurrent(name)

    rows: list[dict[str, Any]] = []
    grids: list[np.ndarray] = []
    try:
        obs = vec_env.reset()
        lstm_states = None  # fresh memory for the first maze
        episode_starts = np.ones((vec_env.num_envs,), dtype=bool)
        actions: list[int] = []
        while len(rows) < len(expected):
            if recurrent:
                action, lstm_states = model.predict(
                    obs,
                    state=lstm_states,
                    episode_start=episode_starts,
                    deterministic=deterministic,
                )
            else:
                action, _ = model.predict(obs, deterministic=deterministic)
            actions.append(int(action[0]))
            obs, _rewards, dones, infos = vec_env.step(action)
            episode_starts = np.asarray(dones, dtype=bool)  # True -> LSTM state reset next call
            if dones[0]:
                row, counts = _episode_record(cfg, infos[0], actions)
                rows.append(row)
                grids.append(counts)
                actions = []
    finally:
        vec_env.close()

    got = [r["maze_seed"] for r in rows]
    if got != expected:
        raise RuntimeError(f"evaluated mazes {got[:5]}... instead of expected order {expected[:5]}...")

    df = pd.DataFrame(rows)
    df.insert(0, "agent", name)
    df.insert(1, "view", view)
    df.insert(2, "seed", int(cfg["seed"]))
    return df[EPISODE_COLUMNS], np.stack(grids)


# ----------------------------------------------------------------------------- aggregation

def summarize(episodes: pd.DataFrame) -> pd.DataFrame:
    """One summary.csv row from the per-maze rows of ONE run."""
    solved = episodes[episodes["solved"] == 1]
    steps_to_goal = float(solved["steps"].mean()) if len(solved) else float("nan")
    path_eff = (
        float((solved["shortest_path_length"] / solved["steps"]).mean()) if len(solved) else float("nan")
    )
    first = episodes.iloc[0]
    return pd.DataFrame([{
        "agent": first["agent"],
        "view": int(first["view"]),
        "seed": int(first["seed"]),
        "success_rate": float(episodes["solved"].mean()),
        "steps_to_goal": steps_to_goal,
        "path_efficiency": path_eff,
        "revisit_rate": float(episodes["revisit_rate"].mean()),
        "unique_cells_visited": float(episodes["unique_cells"].mean()),
    }])[SUMMARY_COLUMNS]


# ----------------------------------------------------------------------------- CSV upsert

def upsert_csv(path: Path, new: pd.DataFrame, sort_extra: tuple[str, ...] = ()) -> None:
    """Add `new` to the CSV, REPLACING any rows with the same (agent, view, seed).

    Written to a temp file and moved into place, so a crash cannot leave a
    half-written CSV. Missing values (documented NaNs) are written as 'NaN'.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        old = pd.read_csv(path)
        drop = new[KEY].drop_duplicates().assign(_drop=1)
        old = old.merge(drop, on=KEY, how="left")
        old = old[old["_drop"].isna()].drop(columns="_drop")
        merged = pd.concat([old, new], ignore_index=True) if len(old) else new.copy()
    else:
        merged = new.copy()

    order = {a: i for i, a in enumerate(AGENT_NAMES)}
    merged = (
        merged.assign(_a=merged["agent"].map(order))
        .sort_values(["_a", "view", "seed", *sort_extra], kind="stable")
        .drop(columns="_a")
    )
    merged = merged[list(new.columns)]
    tmp = path.with_suffix(path.suffix + ".tmp")
    merged.to_csv(tmp, index=False, na_rep="NaN")
    os.replace(tmp, path)


# ----------------------------------------------------------------------------- main

def evaluate_config(
    cfg: dict,
    which: str,
    summary_csv: Path,
    episodes_csv: Path,
    save_visits: bool,
    n_mazes: Optional[int],
) -> pd.DataFrame:
    run_id = run_id_of(cfg)
    ckpt = checkpoint_path(cfg, which)
    if not ckpt.is_file():
        raise FileNotFoundError(f"checkpoint not found: {ckpt} (train this run first)")

    print(f"[{run_id}] evaluating {ckpt.name} on the test split ...", flush=True)
    episodes, counts = run_test_episodes(cfg, ckpt, n_mazes)
    summary = summarize(episodes)

    upsert_csv(episodes_csv, episodes, sort_extra=("maze_seed",))
    upsert_csv(summary_csv, summary)

    if save_visits:
        vdir = summary_csv.parent / "visits"
        vdir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            vdir / f"{run_id}.npz",
            maze_seeds=episodes["maze_seed"].to_numpy(),
            solved=episodes["solved"].to_numpy(),
            visit_counts=counts,
        )

    r = summary.iloc[0]
    print(
        f"[{run_id}] success={r['success_rate']:.2f} steps_to_goal={r['steps_to_goal']:.1f} "
        f"path_eff={r['path_efficiency']:.3f} revisit={r['revisit_rate']:.3f} "
        f"unique_cells={r['unique_cells_visited']:.1f}",
        flush=True,
    )
    return summary


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate trained agent(s) on the 100 test mazes.")
    ap.add_argument("--config", type=Path, nargs="+", required=True,
                    help="one or more configs/exp_<agent>_v<view>_seed<seed>.yaml")
    ap.add_argument("--base", type=Path, default=None, help="base.yaml (default: next to each --config)")
    ap.add_argument("--checkpoint", choices=("best", "final"), default=None,
                    help="default: evaluation.use_checkpoint from base.yaml (reported results use 'best')")
    ap.add_argument("--models-dir", type=str, default=None)
    ap.add_argument("--summary-csv", type=str, default=None)
    ap.add_argument("--episodes-csv", type=str, default=None)
    ap.add_argument("--n-mazes", type=int, default=None,
                    help="only the first N test mazes (quick checks; use a scratch --summary-csv!)")
    ap.add_argument("--no-visits", action="store_true", help="do not save visit counts (.npz)")
    ap.add_argument("--deterministic", action="store_true",
                    help="use argmax actions (overrides evaluation.deterministic; secondary report)")
    args = ap.parse_args(argv)

    failures = 0
    for config_path in args.config:
        try:
            cfg = load_config(config_path, args.base)
            if args.models_dir is not None:
                cfg.setdefault("paths", {})["models_dir"] = args.models_dir
            if args.deterministic:
                cfg["evaluation"]["deterministic"] = True
            validate_config(cfg)

            summary_csv = _resolve(args.summary_csv or cfg["paths"]["summary_csv"])
            episodes_csv = _resolve(args.episodes_csv or cfg["paths"]["episodes_csv"])
            which = args.checkpoint or str(cfg["evaluation"].get("use_checkpoint", "best"))
            if which != "best":
                print(f"WARNING: evaluating the '{which}' checkpoint; reported results should use 'best'.",
                      file=sys.stderr)
            if args.n_mazes is not None and args.summary_csv is None:
                print("WARNING: --n-mazes without --summary-csv will put a partial run into the real results.",
                      file=sys.stderr)

            evaluate_config(cfg, which, summary_csv, episodes_csv, not args.no_visits, args.n_mazes)
        except (FileNotFoundError, ValueError, RuntimeError, yaml.YAMLError) as e:
            print(f"ERROR [{config_path.name}]: {e}", file=sys.stderr)
            failures += 1

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())