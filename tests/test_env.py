

"""Tests for src/env/maze_env.py (Stage 3). Run from repo root: pytest tests/test_env.py"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from gymnasium.utils.env_checker import check_env

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.env.maze import DIRS  # noqa: E402
from src.env.maze_env import MazeEnv  # noqa: E402


@pytest.fixture(scope="module")
def cfg():
    with open(ROOT / "configs" / "base.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_gymnasium_api_compliance(cfg):
    """Environment passes Gymnasium's official check_env utility."""
    env = MazeEnv(cfg, split="val", view_size=3, seed=0)
    check_env(env, skip_render_check=True)


@pytest.mark.parametrize("view_size", [3, 5, 7])
def test_observation_shape_and_center(cfg, view_size):
    """Observation matches (V, V) uint8, agent is always at center, codes match base.yaml."""
    env = MazeEnv(cfg, split="val", view_size=view_size, seed=1)
    obs, _ = env.reset(options={"maze_seed": 10000})
    rad = view_size // 2
    valid_codes = {env.obs_empty, env.obs_wall, env.obs_goal, env.obs_agent}

    assert obs.shape == (view_size, view_size)
    assert obs.dtype == np.uint8
    assert set(np.unique(obs)) <= valid_codes
    assert obs[rad, rad] == env.obs_agent

    rng = np.random.default_rng(42)
    for _ in range(10):
        obs, _, term, trunc, _ = env.step(int(rng.integers(4)))
        assert obs.shape == (view_size, view_size)
        assert obs[rad, rad] == env.obs_agent
        if term or trunc:
            break


def test_out_of_bounds_padded_as_walls(cfg):
    """At start=(1,1) with view=7, cells outside the 15x15 grid appear as obs_wall (2)."""
    env = MazeEnv(cfg, split="val", view_size=7, seed=0)
    obs, _ = env.reset(options={"maze_seed": 10000})
    assert (obs[:2, :] == env.obs_wall).all()
    assert (obs[:, :2] == env.obs_wall).all()


def test_wall_collision_behavior_and_penalty(cfg):
    """Moving into a wall keeps agent in place and applies step + wall penalty."""
    env = MazeEnv(cfg, split="val", view_size=3, seed=0)
    env.reset(options={"maze_seed": 10000})
    start_pos = env.agent_pos  # (1, 1)

    obs, reward, terminated, truncated, info = env.step(0)
    assert env.agent_pos == start_pos
    assert info["hit_wall"] is True
    assert info["wall_hits"] == 1
    assert not terminated and not truncated
    assert np.isclose(reward, env.reward_step + env.reward_wall)


def test_no_information_leakage_outside_view(cfg):
    """Two mazes identical inside the local window must yield the exact same initial obs."""
    env = MazeEnv(cfg, split="train", view_size=3, seed=0)
    seen: dict[bytes, np.ndarray] = {}
    matched = False
    for s in range(50):
        obs, _ = env.reset(options={"maze_seed": s})
        key = obs.tobytes()
        if key in seen:
            assert np.array_equal(obs, seen[key])
            matched = True
            break
        seen[key] = obs
    assert matched, "Expected at least two seeds to share an identical 3x3 starting view"


def test_goal_reaching_and_shortest_path_efficiency(cfg):
    """Following maze.shortest_path reaches goal with path_efficiency == 1.0."""
    env = MazeEnv(cfg, split="test", view_size=3, seed=0)
    _, info = env.reset(options={"maze_seed": 20000})
    path = env.maze.shortest_path

    dir_to_action = {d: idx for idx, d in enumerate(DIRS)}
    total_reward = 0.0
    for curr, nxt in zip(path[:-1], path[1:]):
        dr, dc = nxt[0] - curr[0], nxt[1] - curr[1]
        _, reward, terminated, truncated, info = env.step(dir_to_action[(dr, dc)])
        total_reward += reward

    assert terminated is True
    assert truncated is False
    assert info["is_success"] is True
    assert np.isclose(info["path_efficiency"], 1.0)
    expected_total = env.reward_goal + len(path[:-1]) * env.reward_step
    assert np.isclose(total_reward, expected_total)


def test_timeout_truncation_and_penalty(cfg):
    """Hitting max_steps without reaching goal truncates episode and applies timeout penalty."""
    env = MazeEnv(cfg, split="val", view_size=3, seed=0)
    env.reset(options={"maze_seed": 10000})

    for step_idx in range(1, env.max_steps + 1):
        _, reward, terminated, truncated, info = env.step(0)
        if step_idx < env.max_steps:
            assert not terminated and not truncated
        else:
            assert terminated is False
            assert truncated is True
            assert info["is_success"] is False
            expected_last = env.reward_step + env.reward_wall + env.reward_timeout
            assert np.isclose(reward, expected_last)