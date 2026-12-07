"""Agent factory for The Forgetful Explorer.

All three agents use PPO and the same hyperparameters from configs/base.yaml.
Only the memory mechanism differs:

    basic : PPO (MlpPolicy), current observation only
    stack : PPO (MlpPolicy) + VecFrameStack(n_stack=4)
    lstm  : RecurrentPPO (MlpLstmPolicy) with a learned hidden state

Usage:
    model = build_agent("stack", env, cfg=cfg, seed=1)
    model.learn(total_timesteps=cfg["total_timesteps"])

    # Evaluation must use the SAME wrapping the model was trained with:
    model = load_agent("stack", "runs/models/stack_v3_seed1.zip", env)
    eval_env = model.get_env()
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from sb3_contrib import RecurrentPPO
from stable_baselines3 import PPO
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv, VecFrameStack

AGENT_NAMES = ("basic", "stack", "lstm")
N_STACK = 4

# Feed the network one-hot cell types instead of raw codes (wall=2, goal=3, ... are
# categories, not quantities). Set to False to reproduce the original raw-code setup.
# Checkpoints trained with one setting cannot be loaded with the other.
ONE_HOT_OBS = True


class OneHotObs(gym.ObservationWrapper):
    """(V, V) cell codes -> (4, V, V) float32 one-hot [empty, wall, goal, agent].

    Padding (code 0) maps to all zeros, so VecFrameStack's zero padding at episode
    start is distinguishable from any real frame. Channels come first so that
    VecFrameStack stacks along the channel axis.
    """

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        u = env.unwrapped
        self._codes = (u.obs_empty, u.obs_wall, u.obs_goal, u.obs_agent)
        shape = env.observation_space.shape
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(len(self._codes), *shape), dtype=np.float32
        )

    def observation(self, obs: np.ndarray) -> np.ndarray:
        return np.stack([obs == c for c in self._codes]).astype(np.float32)


# Fallbacks that mirror the design document (Section 6.5). Values in
# configs/base.yaml override these.
DEFAULT_HP: dict[str, Any] = {
    "learning_rate": 3e-4,
    "n_steps": 2048,
    "batch_size": 64,
    "n_epochs": 10,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.01,
    "net_arch": [64, 64],
    "lstm_hidden_size": 64,
    "n_lstm_layers": 1,
}


def _hyperparameters(cfg: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    """Merge defaults with cfg. Accepts flat keys or a nested 'ppo' section."""
    hp = dict(DEFAULT_HP)
    if cfg:
        net = cfg.get("network", {}) or {}
        sections = [
            cfg,
            cfg.get("ppo", {}) or {},
            net,                      # net_arch
            net.get("lstm", {}) or {},  # lstm_hidden_size, n_lstm_layers
        ]
        for section in sections:
            for key in hp:
                if key in section:
                    hp[key] = section[key]
    return hp


def _check_name(name: str) -> None:
    if name not in AGENT_NAMES:
        raise ValueError(f"Unknown agent '{name}'. Expected one of {AGENT_NAMES}.")


def wrap_env(name: str, env: gym.Env | VecEnv) -> VecEnv:
    """Wrap env in a VecEnv, adding 4-frame stacking for the stack agent.

    VecFrameStack zero-pads the stack at episode start and clears it on reset,
    matching Section 6.3 of the design.
    """
    _check_name(name)
    if isinstance(env, VecEnv):
        vec_env = env
    else:
        base_env = OneHotObs(env) if ONE_HOT_OBS else env
        vec_env = DummyVecEnv([lambda: base_env])
    if name == "stack":
        vec_env = VecFrameStack(vec_env, n_stack=N_STACK)
    return vec_env


def build_agent(
    name: str,
    env: gym.Env | VecEnv,
    cfg: Optional[Mapping[str, Any]] = None,
    seed: Optional[int] = None,
    tensorboard_log: Optional[str] = None,
    device: Optional[str] = None,
    verbose: int = 0,
) -> BaseAlgorithm:
    """Build one of the three agents with shared hyperparameters.

    Args:
        name: "basic", "stack", or "lstm".
        env: Gymnasium env or VecEnv. Wrapped automatically for "stack".
        cfg: Parsed configs/base.yaml (merged with the experiment YAML).
        seed: Seeds the policy weights and PPO's internal RNG.
        tensorboard_log: Optional TensorBoard directory.
        device: "auto", "cpu", or "cuda".
        verbose: SB3 verbosity.

    Returns:
        A PPO or RecurrentPPO model. Use model.get_env() to get the wrapped
        env (needed to evaluate the stack agent correctly).
    """
    _check_name(name)
    hp = _hyperparameters(cfg)
    if device is None:  # fall back to ppo.device from the config, else "auto"
        device = ((cfg or {}).get("ppo", {}) or {}).get("device", "auto")
    vec_env = wrap_env(name, env)

    common = dict(
        learning_rate=hp["learning_rate"],
        n_steps=hp["n_steps"],
        batch_size=hp["batch_size"],
        n_epochs=hp["n_epochs"],
        gamma=hp["gamma"],
        gae_lambda=hp["gae_lambda"],
        clip_range=hp["clip_range"],
        ent_coef=hp["ent_coef"],
        seed=seed,
        tensorboard_log=tensorboard_log,
        device=device,
        verbose=verbose,
    )

    if name in ("basic", "stack"):
        return PPO(
            "MlpPolicy",
            vec_env,
            policy_kwargs=dict(net_arch=list(hp["net_arch"])),
            **common,
        )

    # lstm: same MLP sizes, plus a single shared LSTM layer.
    return RecurrentPPO(
        "MlpLstmPolicy",
        vec_env,
        policy_kwargs=dict(
            net_arch=list(hp["net_arch"]),
            lstm_hidden_size=hp["lstm_hidden_size"],
            n_lstm_layers=hp["n_lstm_layers"],
        ),
        **common,
    )


def load_agent(
    name: str,
    path: str,
    env: gym.Env | VecEnv,
    device: str = "auto",
) -> BaseAlgorithm:
    """Load a saved checkpoint and attach it to a correctly wrapped env."""
    _check_name(name)
    vec_env = wrap_env(name, env)
    cls = RecurrentPPO if name == "lstm" else PPO
    return cls.load(path, env=vec_env, device=device)


def is_recurrent(name: str) -> bool:
    """True if evaluation must track lstm_states and episode_starts."""
    _check_name(name)
    return name == "lstm"