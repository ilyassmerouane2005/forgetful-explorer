"""Partially observable grid-maze Gymnasium environment """
from __future__ import annotations

from typing import Any, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.env.maze import DIRS, FLOOR, WALL, Cell, Maze, maze_from_config, split_seeds


class MazeEnv(gym.Env):
    """Partially observable 2D grid maze environment."""

    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        config: dict,
        split: str = "train",
        view_size: Optional[int] = None,
        seed: Optional[int] = None,
        render_mode: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.split = split
        self.render_mode = render_mode

        obs_cfg = config.get("observation", {})
        maze_cfg = config["maze"]

        allowed_views = obs_cfg.get("allowed_views", [3, 5, 7])
        self.view_size = int(view_size if view_size is not None else obs_cfg.get("default_view", 3))
        if self.view_size not in allowed_views:
            raise ValueError(f"view_size must be in {allowed_views}, got {self.view_size}")
        self.radius = self.view_size // 2

        # Read observation encoding directly from configs/base.yaml
        enc = obs_cfg.get("encoding", {})
        self.obs_padding = int(enc.get("padding", 0))
        self.obs_empty = int(enc.get("empty", 1))
        self.obs_wall = int(enc.get("wall", 2))
        self.obs_goal = int(enc.get("goal", 3))
        self.obs_agent = int(enc.get("agent", 4))

        self.max_steps = int(maze_cfg.get("max_steps", 300))

        # Rewards
        rew_cfg = config.get("rewards", {})
        self.reward_goal = float(rew_cfg.get("goal", 100.0))
        self.reward_step = float(rew_cfg.get("step", -0.01))
        self.reward_wall = float(rew_cfg.get("wall", -0.1))
        self.reward_timeout = float(rew_cfg.get("timeout", -10.0))

        # Seed pool
        self.seed_pool = list(split_seeds(config, split))
        if not self.seed_pool:
            raise ValueError(f"Empty seed pool for split={split!r}")

        self._init_seed = seed
        self._seq_idx = 0

        self.maze: Optional[Maze] = None
        self._padded_grid: Optional[np.ndarray] = None
        self.agent_pos: Cell = (1, 1)
        self.steps = 0
        self.visited: set[Cell] = set()
        self.wall_hits = 0

        self.action_space = spaces.Discrete(4)
        high_val = max(self.obs_padding, self.obs_empty, self.obs_wall, self.obs_goal, self.obs_agent)
        self.observation_space = spaces.Box(
            low=0,
            high=high_val,
            shape=(self.view_size, self.view_size),
            dtype=np.uint8,
        )

    def _select_maze(self, maze_seed: Optional[int]) -> Maze:
        if maze_seed is not None:
            return maze_from_config(int(maze_seed), self.config)
        if self.split == "train":
            chosen = int(self.seed_pool[int(self.np_random.integers(len(self.seed_pool)))])
            return maze_from_config(chosen, self.config)
        chosen = self.seed_pool[self._seq_idx % len(self.seed_pool)]
        self._seq_idx += 1
        return maze_from_config(chosen, self.config)

    def _get_obs(self) -> np.ndarray:
        assert self.maze is not None and self._padded_grid is not None
        r, c = self.agent_pos
        rad = self.radius
        obs = self._padded_grid[r : r + 2 * rad + 1, c : c + 2 * rad + 1].copy()

        # Overlay Goal if visible within current local window
        gr, gc = self.maze.goal
        if abs(gr - r) <= rad and abs(gc - c) <= rad:
            obs[gr - r + rad, gc - c + rad] = self.obs_goal

        # Overlay Agent at center
        obs[rad, rad] = self.obs_agent
        return obs

    def _get_info(self, is_success: bool = False, hit_wall: bool = False) -> dict[str, Any]:
        assert self.maze is not None
        shortest = self.maze.shortest_path_length
        efficiency = (shortest / self.steps) if (is_success and self.steps > 0) else 0.0
        return {
            "seed": self.maze.seed,
            "steps": self.steps,
            "is_success": is_success,
            "hit_wall": hit_wall,
            "wall_hits": self.wall_hits,
            "unique_visited": len(self.visited),
            "shortest_path_length": shortest,
            "path_efficiency": efficiency,
        }

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        effective_seed = seed if seed is not None else self._init_seed
        super().reset(seed=effective_seed)
        self._init_seed = None

        if seed is not None or (options and options.get("reset_seq")):
            self._seq_idx = 0

        maze_seed = options.get("maze_seed") if options else None
        self.maze = self._select_maze(maze_seed)

        # Map raw maze values (FLOOR=0, WALL=1) to config codes,
        # and pad out-of-maze cells with obs_wall (2) per base.yaml
        encoded_grid = np.where(self.maze.grid == WALL, self.obs_wall, self.obs_empty).astype(np.uint8)
        self._padded_grid = np.pad(
            encoded_grid,
            pad_width=self.radius,
            mode="constant",
            constant_values=self.obs_wall,
        )

        self.agent_pos = self.maze.start
        self.steps = 0
        self.wall_hits = 0
        self.visited = {self.agent_pos}

        return self._get_obs(), self._get_info()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        assert self.maze is not None, "Call reset() before step()"
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action {action}")

        self.steps += 1
        dr, dc = DIRS[int(action)]
        nr, nc = self.agent_pos[0] + dr, self.agent_pos[1] + dc
        n = self.maze.grid_size

        reward = self.reward_step
        hit_wall = False

        if 0 <= nr < n and 0 <= nc < n and self.maze.grid[nr, nc] == FLOOR:
            self.agent_pos = (nr, nc)
            self.visited.add(self.agent_pos)
        else:
            hit_wall = True
            self.wall_hits += 1
            reward += self.reward_wall

        is_success = self.agent_pos == self.maze.goal
        terminated = False
        truncated = False

        if is_success:
            reward += self.reward_goal
            terminated = True
        elif self.steps >= self.max_steps:
            reward += self.reward_timeout
            truncated = True

        return (
            self._get_obs(),
            float(reward),
            terminated,
            truncated,
            self._get_info(is_success=is_success, hit_wall=hit_wall),
        )

    def render(self) -> Optional[str]:
        if self.maze is None:
            return None
        n = self.maze.grid_size
        lines = []
        for r in range(n):
            row_chars = []
            for c in range(n):
                if (r, c) == self.agent_pos:
                    row_chars.append("A")
                elif (r, c) == self.maze.goal:
                    row_chars.append("G")
                elif self.maze.grid[r, c] == WALL:
                    row_chars.append("#")
                else:
                    row_chars.append(" ")
            lines.append("".join(row_chars))
        return "\n".join(lines)