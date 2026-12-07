"""Non-learning reference agents for The Forgetful Explorer.

These give context for the PPO results:

    RandomAgent     : uniform random actions (lower bound).
    WallFollower    : hand-coded right-hand-rule agent. It only reads the
                      local V x V observation and keeps a single piece of
                      memory (its heading). In a perfect maze this solves
                      every maze eventually, so it shows how much a simple
                      hand-written memory rule can achieve.

Both expose the same interface:

    agent.reset()                 # call at the start of every episode
    action = agent.act(obs)       # obs is the V x V local observation

Observation encoding (configs/base.yaml, as produced by maze_env.py):
    0 padding, 1 empty, 2 wall, 3 goal, 4 agent (always at the window center).
The codes are passed in from the config, never hardcoded in the logic.
Actions (design Section 2.3):
    0 up, 1 down, 2 left, 3 right.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3
# Defaults mirror base.yaml; build_baseline() overrides them from the config.
DEFAULT_PADDING, DEFAULT_WALL, DEFAULT_GOAL = 0, 2, 3

# Clockwise order, so "turn right" is heading + 1.
_HEADINGS = (UP, RIGHT, DOWN, LEFT)
_DELTAS = {UP: (-1, 0), RIGHT: (0, 1), DOWN: (1, 0), LEFT: (0, -1)}


def _as_grid(obs: np.ndarray) -> np.ndarray:
    """Return obs as a square V x V grid (handles flattened input)."""
    arr = np.asarray(obs)
    if arr.ndim == 1:
        v = int(round(np.sqrt(arr.size)))
        if v * v != arr.size:
            raise ValueError(f"Cannot reshape observation of size {arr.size} to a square grid.")
        arr = arr.reshape(v, v)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"Expected a square V x V observation, got shape {arr.shape}.")
    return arr


class RandomAgent:
    """Uniform random policy."""

    def __init__(self, seed: Optional[int] = None) -> None:
        self.rng = np.random.default_rng(seed)

    def reset(self) -> None:
        pass

    def act(self, obs: np.ndarray) -> int:
        return int(self.rng.integers(0, 4))


class WallFollower:
    """Right-hand-rule wall follower using only the local observation.

    Priority each step: step into an adjacent goal, else turn right, go
    straight, turn left, or turn back. Only the heading is remembered.
    """

    def __init__(
        self,
        seed: Optional[int] = None,
        wall: int = DEFAULT_WALL,
        goal: int = DEFAULT_GOAL,
        padding: int = DEFAULT_PADDING,
    ) -> None:
        self.rng = np.random.default_rng(seed)
        self.heading = UP
        self.wall = int(wall)
        self.goal = int(goal)
        self.padding = int(padding)

    def reset(self) -> None:
        # Start heading is arbitrary; random avoids a fixed-direction bias.
        self.heading = int(self.rng.choice(_HEADINGS))

    def act(self, obs: np.ndarray) -> int:
        grid = _as_grid(obs)
        c = grid.shape[0] // 2

        def cell(direction: int) -> int:
            dr, dc = _DELTAS[direction]
            return int(grid[c + dr, c + dc])

        # An adjacent goal always wins.
        for direction in _HEADINGS:
            if cell(direction) == self.goal:
                self.heading = direction
                return direction

        idx = _HEADINGS.index(self.heading)
        # right, straight, left, back
        for offset in (1, 0, -1, 2):
            direction = _HEADINGS[(idx + offset) % 4]
            if cell(direction) not in (self.wall, self.padding):
                self.heading = direction
                return direction

        return self.heading  # fully enclosed; should not happen in a perfect maze


def _reset_env(env: Any, maze_seed: int):
    """Reset env on a specific maze.

    ASSUMPTION: maze_env.py accepts the maze seed via reset(options={"maze_seed": ...}).
    Adapt this one function if your env exposes it differently.
    """
    out = env.reset(options={"maze_seed": maze_seed})
    return out[0] if isinstance(out, tuple) else out


def evaluate_baseline(
    agent: Any,
    env: Any,
    maze_seeds: range | list[int],
    max_steps: int = 300,
) -> dict[str, float]:
    """Run one episode per maze seed and return the summary.csv metrics.

    Reported metrics match design Section 9.1:
        success_rate, steps_to_goal (solved only), path_efficiency (solved only).

    ASSUMPTIONS about the env's step() info dict (adapt if names differ):
        info["is_success"]            -> bool, True if goal reached
        info["shortest_path_length"]  -> int, BFS shortest path for this maze
    """
    solved, steps_list, eff_list = 0, [], []

    for seed in maze_seeds:
        obs = _reset_env(env, seed)
        agent.reset()
        info: dict = {}
        steps = 0
        for steps in range(1, max_steps + 1):
            obs, _reward, terminated, truncated, info = env.step(agent.act(obs))
            if terminated or truncated:
                break

        if info.get("is_success", False):
            solved += 1
            steps_list.append(steps)
            shortest = info.get("shortest_path_length")
            if shortest is not None:
                eff_list.append(shortest / steps)

    n = len(list(maze_seeds))
    return {
        "success_rate": solved / n if n else float("nan"),
        "steps_to_goal": float(np.mean(steps_list)) if steps_list else float("nan"),
        "path_efficiency": float(np.mean(eff_list)) if eff_list else float("nan"),
    }


BASELINES = {
    "random": RandomAgent,
    "wall_follower": WallFollower,
}


def build_baseline(name: str, seed: Optional[int] = None, cfg: Optional[dict] = None):
    """Factory mirroring build_agent: build_baseline('random' | 'wall_follower', cfg=cfg).

    cfg is the parsed base.yaml; the wall follower reads its observation codes
    from cfg["observation"]["encoding"] so it always matches maze_env.py.
    """
    if name not in BASELINES:
        raise ValueError(f"Unknown baseline '{name}'. Expected one of {tuple(BASELINES)}.")
    if name == "wall_follower":
        enc = ((cfg or {}).get("observation", {}) or {}).get("encoding", {}) or {}
        return WallFollower(
            seed=seed,
            wall=enc.get("wall", DEFAULT_WALL),
            goal=enc.get("goal", DEFAULT_GOAL),
            padding=enc.get("padding", DEFAULT_PADDING),
        )
    return BASELINES[name](seed=seed)