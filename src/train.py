"""Train ONE agent of The Forgetful Explorer (design Stage 7).

Usage (from the repo root):
    python src/train.py --config configs/exp_<agent>_v<view>_seed<seed>.yaml

What it does:
1. Loads configs/base.yaml (same folder as the experiment file, or --base)
       and merges the experiment file on top (it overrides only agent/view/seed).
2. Seeds Python `random`, NumPy, PyTorch, the training-maze sampler and the
       PPO policy weights with the run seed.
3. Trains on mazes sampled uniformly from the TRAIN split (4 parallel envs).
4. Every `eval_freq` timesteps evaluates on the 100 VALIDATION mazes
       (10000-10099, fixed order, policy mode per evaluation.deterministic, same wrapping as training:
       VecFrameStack for "stack", lstm_states/episode_starts for "lstm").
5. Saves the best-validation checkpoint (highest success rate, ties broken
       by lower mean steps) to  <models_dir>/<run_id>.zip  and the last model to
       <models_dir>/<run_id>_final.zip.
6. Writes <logs_dir>/<run_id>/training_log.csv with the columns
       timestep, episode_reward, policy_loss, value_loss, val_success_rate.

Test mazes (20000-20099) are never touched here.

Optional overrides for smoke tests / pilots:
    --total-timesteps N   --eval-freq N   --models-dir DIR   --logs-dir DIR
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import deque
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch as th
import yaml
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv

from src.agents import (
    AGENT_NAMES,
    N_STACK,
    ONE_HOT_OBS,
    OneHotObs,
    build_agent,
    is_recurrent,
    wrap_env,
)
from src.env.maze import split_seeds
from src.env.maze_env import MazeEnv

LOG_COLUMNS = ("timestep", "episode_reward", "policy_loss", "value_loss", "val_success_rate")
ROLLING_WINDOW = 100  # episodes used for the rolling mean return
N_ENVS = 16            # parallel training envs (total rollout = ppo.n_steps * N_ENVS)


#  configuration

def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], val)
        else:
            out[key] = val
    return out


def _read_yaml(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"config not found: {path}")
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return data


def load_config(exp_path: Path, base_path: Optional[Path] = None) -> dict:
    """base.yaml merged with the experiment file (experiment wins)."""
    resolved_base = base_path if base_path is not None else exp_path.parent / "base.yaml"
    return _deep_merge(_read_yaml(resolved_base), _read_yaml(exp_path))


def _sec(d: Any, *keys: str) -> dict:
    """d[k1][k2]... as a dict, or {} if any level is missing or not a mapping."""
    cur = d
    for k in keys:
        cur = cur.get(k) if isinstance(cur, dict) else None
    return cur if isinstance(cur, dict) else {}


def validate_config(cfg: dict) -> None:
    """Raise ValueError listing every problem found in the merged config."""
    errors: list[str] = []

    def is_int(x: Any) -> bool:
        return isinstance(x, int) and not isinstance(x, bool)

    def is_pos_int(x: Any) -> bool:
        return is_int(x) and x > 0

    agent, view, seed = cfg.get("agent"), cfg.get("view"), cfg.get("seed")
    if agent not in AGENT_NAMES:
        errors.append(f"agent must be one of {AGENT_NAMES}, got {agent!r}")
    allowed = _sec(cfg, "observation").get("allowed_views")
    if not isinstance(allowed, list) or view not in allowed:
        errors.append(f"view {view!r} must be in observation.allowed_views {allowed!r}")
    if not is_int(seed) or seed < 0:
        errors.append(f"seed must be a non-negative int, got {seed!r}")

    maze = _sec(cfg, "maze")
    if not is_pos_int(maze.get("max_steps")):
        errors.append(f"maze.max_steps must be a positive int, got {maze.get('max_steps')!r}")

    ranges: dict[str, tuple[int, int]] = {}
    for name in ("train", "val", "test"):
        s = _sec(cfg, "splits").get(name)
        if not isinstance(s, dict) or not is_int(s.get("start")) or not is_int(s.get("end")) or s["start"] > s["end"]:
            errors.append(f"splits.{name} needs integer start <= end")
        else:
            ranges[name] = (s["start"], s["end"])
    names = list(ranges)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            if ranges[a][0] <= ranges[b][1] and ranges[b][0] <= ranges[a][1]:
                errors.append(f"splits {a} {ranges[a]} and {b} {ranges[b]} overlap")

    tr = _sec(cfg, "training")
    for key in ("total_timesteps", "eval_freq", "log_interval", "n_val_mazes"):
        if not is_pos_int(tr.get(key)):
            errors.append(f"training.{key} must be a positive int, got {tr.get(key)!r}")
    if "val" in ranges and is_int(tr.get("n_val_mazes")):
        val_size = ranges["val"][1] - ranges["val"][0] + 1
        if tr["n_val_mazes"] != val_size:
            errors.append(f"training.n_val_mazes ({tr['n_val_mazes']}) must equal val seed range size ({val_size})")

    ppo = _sec(cfg, "ppo")
    for key in (
        "learning_rate",
        "n_steps",
        "batch_size",
        "n_epochs",
        "gamma",
        "gae_lambda",
        "clip_range",
        "ent_coef",
        "device",
    ):
        if key not in ppo:
            errors.append(f"ppo.{key} is missing")
    if "n_steps" in ppo and not is_pos_int(ppo["n_steps"]):
        errors.append(f"ppo.n_steps must be a positive int, got {ppo['n_steps']!r}")
    if "batch_size" in ppo and not is_pos_int(ppo["batch_size"]):
        errors.append(f"ppo.batch_size must be a positive int, got {ppo['batch_size']!r}")
    if is_pos_int(ppo.get("n_steps")) and is_pos_int(ppo.get("batch_size")):
        rollout_size = ppo["n_steps"] * N_ENVS
        if ppo["batch_size"] > rollout_size:
            errors.append(f"ppo.batch_size ({ppo['batch_size']}) cannot exceed rollout size ({rollout_size})")
        elif rollout_size % ppo["batch_size"] != 0:
            errors.append(f"rollout size ({rollout_size}) must be divisible by ppo.batch_size ({ppo['batch_size']})")
    if "device" in ppo and (not isinstance(ppo["device"], str) or not ppo["device"].strip()):
        errors.append(f"ppo.device must be a non-empty string, got {ppo['device']!r}")

    net = _sec(cfg, "network")
    if "net_arch" not in net:
        errors.append("network.net_arch is missing")
    if _sec(net, "stack").get("n_stack") != N_STACK:
        errors.append(f"network.stack.n_stack must be {N_STACK} (src/agents.py N_STACK)")
    for key in ("lstm_hidden_size", "n_lstm_layers"):
        if key not in _sec(net, "lstm"):
            errors.append(f"network.lstm.{key} is missing")

    paths = _sec(cfg, "paths")
    for key in ("models_dir", "logs_dir"):
        if key not in paths or not isinstance(paths[key], str) or not paths[key].strip():
            errors.append(f"paths.{key} must be a non-empty string")

    if "deterministic" not in _sec(cfg, "evaluation"):
        errors.append("evaluation.deterministic is missing")

    if errors:
        raise ValueError("invalid configuration:\n  - " + "\n  - ".join(errors))


def agent_cfg(cfg: dict) -> dict:
    """Flat hyperparameter dict for build_agent (it reads flat keys or 'ppo').

    base.yaml keeps net_arch / lstm settings under `network`, which
    build_agent would not see, so they are flattened here.
    """
    flat = dict(cfg["ppo"])
    flat["net_arch"] = list(cfg["network"]["net_arch"])
    flat["lstm_hidden_size"] = cfg["network"]["lstm"]["lstm_hidden_size"]
    flat["n_lstm_layers"] = cfg["network"]["lstm"]["n_lstm_layers"]
    return flat


def run_id_of(cfg: dict) -> str:
    return f"{cfg['agent']}_v{cfg['view']}_seed{cfg['seed']}"


def _resolve(path_str: str | Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else ROOT / p


#  validation

def evaluate_on_val(model: Any, cfg: dict) -> dict[str, float]:
    """Run the model once on each validation maze, in fixed order.

    A fresh val env is built every time so the maze order always starts at the
    first val seed. It is wrapped identically to the training env (VecFrameStack
    for "stack"); recurrent agents maintain lstm_states / episode_starts.
    """
    name, view = cfg["agent"], cfg["view"]
    n_mazes = int(cfg["training"]["n_val_mazes"])
    deterministic = bool(cfg["evaluation"]["deterministic"])
    expected_seeds = list(split_seeds(cfg, "val"))[:n_mazes]

    val_vec = wrap_env(name, MazeEnv(cfg, split="val", view_size=view))
    recurrent = is_recurrent(name)
    try:
        obs = val_vec.reset()
        lstm_states = None
        episode_starts = np.ones((val_vec.num_envs,), dtype=bool)
        seeds: list[int] = []
        successes: list[bool] = []
        steps: list[int] = []
        while len(seeds) < n_mazes:
            if recurrent:
                action, lstm_states = model.predict(
                    obs,
                    state=lstm_states,
                    episode_start=episode_starts,
                    deterministic=deterministic,
                )
            else:
                action, _ = model.predict(obs, deterministic=deterministic)
            obs, _rewards, dones, infos = val_vec.step(action)
            episode_starts = np.asarray(dones, dtype=bool)
            for idx, done in enumerate(dones):
                if done:
                    info = infos[idx]
                    seeds.append(int(info["seed"]))
                    successes.append(bool(info["is_success"]))
                    steps.append(int(info["steps"]))
                    if len(seeds) >= n_mazes:
                        break
    finally:
        val_vec.close()

    if seeds != expected_seeds:
        raise RuntimeError(
            f"validation visited mazes {seeds} instead of expected order {expected_seeds}"
        )
    return {
        "success_rate": float(np.mean(successes)),
        "mean_steps": float(np.mean(steps)),  # failed episodes count their full length
    }


#  callback

class TrainCallback(BaseCallback):
    """Rolling-reward logging, periodic validation and best-checkpoint saving."""

    def __init__(self, cfg: dict, run_id: str, models_dir: Path, log_path: Path) -> None:
        super().__init__(verbose=0)
        self.cfg = cfg
        self.run_id = run_id
        self.models_dir = models_dir
        self.log_path = log_path
        self.eval_freq = int(cfg["training"]["eval_freq"])
        self.log_interval = int(cfg["training"]["log_interval"])
        self.save_best = bool(cfg["training"].get("save_best", True))

        self._next_eval = self.eval_freq
        self._n_evals = 0
        self._n_episodes = 0
        self._rewards: deque[float] = deque(maxlen=ROLLING_WINDOW)
        self._policy_loss: Optional[float] = None
        self._value_loss: Optional[float] = None
        self._best_key: Optional[tuple[float, float]] = None
        self._fh: Optional[Any] = None
        self._writer: Optional[Any] = None

    @staticmethod
    def _fmt(x: Optional[float]) -> str | float:
        return "" if x is None else x

    def _write_row(self, val_success: Optional[float] = None) -> None:
        if self._writer is None or self._fh is None:
            return
        rolling = float(np.mean(self._rewards)) if self._rewards else None
        self._writer.writerow([
            int(self.num_timesteps),
            self._fmt(rolling),
            self._fmt(self._policy_loss),
            self._fmt(self._value_loss),
            self._fmt(val_success),
        ])
        self._fh.flush()

    def _on_training_start(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.log_path, "w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._fh)
        self._writer.writerow(LOG_COLUMNS)
        self._fh.flush()

    def _on_rollout_end(self) -> None:
        # The losses of the previous update are still held by the SB3 logger here.
        logger = getattr(self.model, "logger", None)
        values = getattr(logger, "name_to_value", None)
        if isinstance(values, dict):
            if "train/policy_gradient_loss" in values:
                self._policy_loss = float(values["train/policy_gradient_loss"])
            if "train/value_loss" in values:
                self._value_loss = float(values["train/value_loss"])

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", ()):
            ep = info.get("episode") if isinstance(info, dict) else None
            if ep is not None:
                self._rewards.append(float(ep["r"]))
                self._n_episodes += 1
                if self._n_episodes % self.log_interval == 0:
                    self._write_row()
        if self.num_timesteps >= self._next_eval:
            self._validate()
            while self._next_eval <= self.num_timesteps:
                self._next_eval += self.eval_freq
        return True

    def _on_training_end(self) -> None:
        if self._n_evals == 0:  # budget smaller than eval_freq: still produce a checkpoint
            self._validate()
        self.close()

    def close(self) -> None:
        """Close the CSV file (safe to call more than once)."""
        if self._fh is not None and not self._fh.closed:
            self._fh.close()
        self._fh = None
        self._writer = None

    def _validate(self) -> None:
        # Validation follows evaluation.deterministic from base.yaml (false = sample actions,
        # the standard way to score a PPO policy; a memoryless argmax policy can loop forever).
        # A fixed torch seed makes every validation reproducible, and the training RNG state
        # is restored afterwards so validation never changes how training proceeds.
        rng_state = th.get_rng_state()
        th.manual_seed(12345)
        try:
            res = evaluate_on_val(self.model, self.cfg)
        finally:
            th.set_rng_state(rng_state)
        self._n_evals += 1
        self._write_row(val_success=res["success_rate"])

        key = (res["success_rate"], -res["mean_steps"])  # higher success, then fewer steps
        improved = self._best_key is None or key > self._best_key
        if improved:
            self._best_key = key
            if self.save_best:
                self.model.save(str(self.models_dir / f"{self.run_id}.zip"))
        print(
            f"[{self.run_id}] t={self.num_timesteps} val_success={res['success_rate']:.2f} "
            f"val_mean_steps={res['mean_steps']:.1f}" + ("  <- best" if improved else ""),
            flush=True,
        )


#  main

def train(cfg: dict) -> None:
    run_id = run_id_of(cfg)
    models_dir = _resolve(cfg["paths"]["models_dir"])
    log_path = _resolve(cfg["paths"]["logs_dir"]) / run_id / "training_log.csv"
    models_dir.mkdir(parents=True, exist_ok=True)

    seed = int(cfg["seed"])
    set_random_seed(seed)
    th.set_num_threads(1)  # tiny networks; keeps parallel runs from competing

    def _make_env(rank: int):
        env = Monitor(MazeEnv(cfg, split="train", view_size=cfg["view"], seed=seed + rank))
        return OneHotObs(env) if ONE_HOT_OBS else env

    train_env = DummyVecEnv([lambda r=r: _make_env(r) for r in range(N_ENVS)])
    model = build_agent(
        cfg["agent"],
        train_env,
        cfg=agent_cfg(cfg),
        seed=seed,
        device=cfg["ppo"]["device"],
    )

    callback = TrainCallback(cfg, run_id, models_dir, log_path)
    print(f"[{run_id}] training for {cfg['training']['total_timesteps']} timesteps", flush=True)
    try:
        model.learn(total_timesteps=int(cfg["training"]["total_timesteps"]), callback=callback)
        if cfg["training"].get("save_final", True):
            model.save(str(models_dir / f"{run_id}_final.zip"))
    finally:
        callback.close()
        vec_env = model.get_env()
        if vec_env is not None:
            vec_env.close()
        else:
            train_env.close()
    print(f"[{run_id}] done. log: {log_path}", flush=True)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Train one agent from an experiment config.")
    ap.add_argument("--config", type=Path, required=True, help="configs/exp_<agent>_v<view>_seed<seed>.yaml")
    ap.add_argument("--base", type=Path, default=None, help="base.yaml (default: next to --config)")
    ap.add_argument("--total-timesteps", type=int, default=None)
    ap.add_argument("--eval-freq", type=int, default=None)
    ap.add_argument("--models-dir", type=str, default=None)
    ap.add_argument("--logs-dir", type=str, default=None)
    args = ap.parse_args(argv)

    try:
        cfg = load_config(args.config, args.base)
        if args.total_timesteps is not None:
            cfg.setdefault("training", {})["total_timesteps"] = args.total_timesteps
        if args.eval_freq is not None:
            cfg.setdefault("training", {})["eval_freq"] = args.eval_freq
        if args.models_dir is not None:
            cfg.setdefault("paths", {})["models_dir"] = args.models_dir
        if args.logs_dir is not None:
            cfg.setdefault("paths", {})["logs_dir"] = args.logs_dir
        validate_config(cfg)
    except (FileNotFoundError, ValueError, yaml.YAMLError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    if args.config.stem != f"exp_{run_id_of(cfg)}":
        print(
            f"WARNING: file name {args.config.name} does not match its content "
            f"(expected exp_{run_id_of(cfg)}.yaml)",
            file=sys.stderr,
        )

    train(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())