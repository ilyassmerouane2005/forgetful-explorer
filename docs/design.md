# The Forgetful Explorer: Can an AI Escape a Maze It Cannot Fully See?
---

## 1. Goal and Research Question

### 1.1 Project Overview

The goal of this project is to investigate how memory affects the ability of reinforcement-learning agents to navigate partially observable environments.

We create a maze environment in which an agent must find the exit without seeing the entire maze. At each step the agent observes only a limited local area around its current position (3 × 3, 5 × 5 or 7 × 7 cells, depending on the experiment condition). Information about previously visited areas is no longer visible once the agent moves away.

We train and compare three types of reinforcement-learning agents:

- **Basic Agent (PPO):** decides using only the current observation, with no explicit memory.
- **Stack Agent (PPO + Frame Stacking):** receives the last 4 consecutive observations, so it can use recent visual history.
- **LSTM Agent (Recurrent PPO):** keeps a recurrent hidden state that can carry information across the whole episode.

We test these agents across three field-of-view sizes (3 × 3, 5 × 5, 7 × 7) and three run seeds (27 runs in total) to study how performance, exploration behavior and consistency change across architectures and visibility levels.

The project focuses not only on *whether* an agent escapes the maze, but on *how* it explores and navigates.

### 1.2 Main Goal

Determine whether and how memory improves an agent's ability to navigate partially observable mazes across different levels of visibility. In particular:

- Do agents with memory achieve higher success rates than agents relying only on the current observation?
- Does memory help agents find shorter, more efficient paths?
- Do different memory mechanisms lead to different exploration behaviors?
- How does the usefulness of memory change as the field of view grows from 3 × 3 to 5 × 5 and 7 × 7?

### 1.3 Research Question

**How does memory affect the performance and exploration behavior of reinforcement-learning agents navigating randomly generated mazes under different levels of partial observability?**

### 1.4 Sub-Research Questions

1. **Performance (H1):** Do agents with memory achieve better success rates and navigation efficiency than an agent without explicit memory?
2. **Memory mechanism (H2):** How do frame stacking and recurrent memory (LSTM) differ in their ability to solve partially observable mazes?
3. **Exploration behavior (H3):** How does memory influence the way agents explore, revisit previously visited cells and discover the exit?
4. **Field of view (H4, H5):** How does the observation window (3 × 3, 5 × 5, 7 × 7) affect performance in general, and how does it change the gap between memoryless and memory-based agents?

### 1.5 Research Hypotheses

This is the single, authoritative list of hypotheses. Section 9.4 refers to the same labels.

- **H1 (memory helps):** Agents with memory (stack, lstm) perform better than the basic agent in partially observable mazes.
- **H2 (LSTM > stack):** The LSTM agent develops more effective long-term navigation than the frame-stacking agent, because its memory is not limited to 4 steps. On the 11 × 11 grid this gap is expected to be sharpest at 3 × 3; at 5 × 5 and 7 × 7 the view already covers most of the 9 × 9 interior, so stack may be competitive with lstm there (Section 9.4).
- **H3 (exploration efficiency):** Memory-based agents revisit fewer previously explored cells and explore more efficiently. Qualitatively, a well-trained LSTM agent should visit each dead-end cell at most about twice (one entry pass, one exit pass).
- **H4 (memory × visibility interaction):** The advantage of memory-based agents over the basic agent is largest at 3 × 3 and narrows at 5 × 5 and 7 × 7.
- **H5 (view-size gain):** For all agents, larger views improve results: success rate 7 × 7 > 5 × 5 > 3 × 3.

These are hypotheses, not predetermined results. The experiments determine whether the evidence supports them.

### 1.6 Expected Contribution

A controlled experimental comparison of memory mechanisms under partial observability. By fixing the maze environment, testing three field-of-view sizes and repeating each configuration across three run seeds (27 runs), we study the relationship between visibility, memory, navigation performance and exploration behavior, and when memory is most useful.

### 1.7 Known Limitations

- **Only 3 run seeds per configuration.** Mean ± standard deviation over 3 values is a weak estimate of variance. Per-seed values are always reported next to the aggregates, and per-maze results (100 mazes per model) are used for bootstrap confidence intervals.
- **Small, fixed maze size** (11 × 11 grid, 5 × 5 logical cells; see Section 2.2). The maze was shrunk from 15 × 15 after the Stage 6 pilot showed the larger maze was too sparse for stable on-policy PPO within the 500,000-step budget (Section 8.4). Results may not transfer to larger mazes. The small layout space also means that train, validation and test splits are checked for identical (grid, goal) layouts, not only for disjoint seeds (Section 5.5).
- **Single training budget** (500,000 timesteps). LSTM agents may need more samples than feedforward agents, so a "no gain" result for LSTM may reflect under-training rather than uselessness of memory.
- **Shared hyperparameters** are tuned once, not per agent, to keep the comparison controlled. This may favor one architecture.
- **Fixed start position.** The start is always grid cell `(1, 1)`; only the goal varies between mazes. Results may not transfer to mazes with random starts.
- **Goal distance constraint.** The goal is drawn only among cells at least 6 grid steps (BFS shortest path, i.e. 3 logical moves) from the start, so very short mazes (goal within 1–2 logical moves of the start) are not represented.

---

## 2. Environment

### 2.1 Environment Overview

The project uses a custom grid-based maze environment for studying navigation under partial observability. Each maze is an 11 × 11 grid containing:

- **Walls:** obstacles that block movement.
- **Empty cells:** walkable spaces.
- **Start position:** the agent's initial location. Fixed at grid cell `(1, 1)` (top-left logical cell).
- **Goal position:** the exit. **Random per maze seed**: it is drawn among logical cells whose BFS shortest path from the start is at least `min_goal_path_length` (6 grid steps, set in `base.yaml`). The goal differs between maze seeds but is identical every time the same seed is used.

The goal is random, not fixed, on purpose. With a fixed goal (for example the bottom-right corner), an agent could learn a memoryless bias such as "mostly go down and right", which would inflate the basic agent and shrink the memory effect we want to measure.

The agent cannot access the full maze layout during an episode. The maze generator and the environment do have the full layout, which they use to generate valid mazes, validate moves and compute shortest paths.

### 2.2 Maze Generation

Mazes are generated with the **Recursive Backtracking** algorithm (Depth-First Search), seeded by an integer maze seed. The same seed and settings always reproduce the same maze.

**Grid geometry.** On the 11 × 11 grid, logical cells sit at odd coordinates `(1, 3, 5, 7, 9)` and the cells between them (even coordinates) are either walls or carved passages. The maze is therefore a **5 × 5 logical maze (25 logical cells)** drawn on an 11 × 11 grid, surrounded by a one-cell outer wall ring (the walkable interior is 9 × 9). Consequences:

- Moving from one logical cell to its neighbor takes **2 grid steps**.
- The longest possible start-to-goal path is bounded by 24 logical moves = **48 grid steps**; typical shortest paths are well below that. The 300-step limit is therefore roughly 6× the worst-case optimal path.
- A 7 × 7 field of view covers most of the 9 × 9 interior, so the 7 × 7 condition is expected to be much easier than 3 × 3 and to leave less room for memory to matter, while the 3 × 3 view stays strictly local.

The generator guarantees that:

- Every maze has exactly one start and exactly one goal.
- The goal is a logical cell (odd coordinates) different from the start.
- The BFS shortest path from start to goal is at least `min_goal_path_length` grid steps.
- Start and goal are connected.
- At least one valid path exists between them.
- The layout **and the goal position** are reproducible from the maze seed.

**Goal selection.** After carving the maze, the generator computes BFS distances from the start to every logical cell, keeps the cells with distance >= `min_goal_path_length`, and picks one using a random generator seeded by the maze seed. If no cell qualifies (only possible if the threshold is raised too high), it falls back to the farthest cell and the test suite flags that seed.

Recursive Backtracking produces **perfect mazes**: all walkable cells are connected and there is exactly one simple path between any two walkable cells. The generator also computes the shortest start-to-goal path (BFS), used as the reference for path efficiency.

### 2.3 Grid Structure and Movement

Each grid cell is a wall or a walkable space; start and goal are stored separately. The agent has four discrete actions:

| Action | Movement |
|--------|----------|
| 0 | Move Up |
| 1 | Move Down |
| 2 | Move Left |
| 3 | Move Right |

Rules:

- The agent moves one grid cell per action.
- The agent cannot move through walls; moving into a wall leaves it in place.
- The agent reaches the goal when it enters the goal cell.

### 2.4 Episode Definition

An episode is one attempt to escape one maze:

1. The environment generates or selects a maze.
2. The agent is placed at the start position.
3. The agent receives its initial observation.
4. The agent repeatedly selects an action.
5. The environment applies it and returns the next observation, reward, termination status and extra info.
6. The episode ends when the agent reaches the goal or the step limit is reached.

The maximum episode length is **300 steps**. The environment exposes `reset()` (starts an episode, returns the initial observation) and `step(action)` (returns observation, reward, `terminated`, `truncated`, `info`).

### 2.5 Episode Termination

- **Successful termination:** the agent reaches the goal (`terminated=True`).
- **Time-limit truncation:** 300 steps pass without reaching the goal (`truncated=True`, following Gymnasium semantics so that PPO value bootstrapping treats a time-out correctly).

The environment records in `info` whether the episode succeeded or timed out. `info` also records the visit count of each cell, which is used for exploration metrics (Section 9.1). `info` is **never** part of the observation.

### 2.6 Environment Reproducibility

The same maze seed and environment settings always produce the same maze, including the same goal position. Training, validation and test mazes use **disjoint seed ranges** and share **no identical (grid, goal) layout** (Section 5), so we can measure generalization to unseen mazes. Maze size, generation algorithm, movement rules and episode limit are identical in all experiments.

---

## 3. Observation

### 3.1 Partial Observability

The agent cannot see the full 11 × 11 maze. It receives only a local view centered on its current position. As it moves, the view moves with it, so information about visited areas is lost unless the agent remembers it. The complete layout is never given to the agent.

### 3.2 Field of View

| View Size | Vision Radius | Visible Range Around Agent | Max Visible Cells | Partial Observability Level |
|-----------|---------------|----------------------------|-------------------|-----------------------------|
| 3 × 3 | 1 | 1 cell in each direction | 9 | High (strictest) |
| 5 × 5 | 2 | 2 cells in each direction | 25 | Medium |
| 7 × 7 | 3 | 3 cells in each direction | 49 | Low (widest local view) |

In all conditions the agent is at the center of the window, the window moves with the agent, and the view size is fixed within a run.

Note: because the logical maze uses a 2-cell stride, a 3 × 3 view only shows the agent's adjacent wall/passage cells, and a 5 × 5 view shows the neighboring logical cells. On the 11 × 11 grid the walkable interior is only 9 × 9, so a 7 × 7 view already covers most of the interior around the agent, whereas a 3 × 3 view stays strictly local. This is why the memory advantage is expected to be largest at 3 × 3 (Section 9.4).

### 3.3 Observation Representation

The observation is a V × V numerical grid (V = 3, 5 or 7), encoded as follows:

| Value | Meaning |
|-------|---------|
| 0 | **Reserved: padding / no information** (used only by frame-stack padding at the start of an episode) |
| 1 | Empty (walkable) cell |
| 2 | Wall |
| 3 | Goal |
| 4 | Agent's current position (always the center cell) |

Design notes:

- **Why 0 is reserved.** `VecFrameStack` zero-pads the missing frames at the start of an episode. If `0` also meant "empty cell", the Stack Agent could not distinguish padding from real empty cells. Reserving `0` removes this ambiguity.
- **Out-of-maze cells** that fall inside the window are encoded as walls (value 2), but only when they enter the field of view.
- **The agent cell (4)** is always at the center, so it carries no information. It is kept for readability and debugging only.
- Values are passed to the networks as float32 (optionally scaled by 1/4). The encoding is identical for all three agents.

The observation contains only information inside the current field of view. It never contains the full maze, a visited-cells map, the agent's coordinates or the goal's coordinates.

### 3.4 Observation Updates

At the start of an episode the agent receives an observation centered on the start position. After every action:

1. The environment updates the agent position under the movement rules.
2. A new V × V window is extracted around the new position.
3. Cells outside the maze that fall inside the window are encoded as walls.
4. The observation is returned to the agent.
5. The agent selects its next action.

### 3.5 Observation and Memory

For a given field of view, all three agents receive the same local observation at each step. They differ only in how they use previous steps:

- **Basic (PPO):** current observation only.
- **Stack (PPO + frame stacking):** the last 4 observations.
- **LSTM (Recurrent PPO):** current observation plus a recurrent hidden state.

### 3.6 Observation Limitations

To preserve partial observability:

- The agent cannot access the complete maze grid or the shortest path.
- It cannot see walls or empty cells outside its field of view.
- It does not receive a map of visited locations or its own coordinates.
- Maze boundaries are only revealed when they enter the view.
- It must navigate from the current observation and, depending on architecture, memory of previous steps.

The generator and environment use the full maze internally for generation, move validation and evaluation, but this information is never exposed to the agent. `tests/test_env.py` verifies this (Stage 3).

---

## 4. Reward Function

### 4.1 Reward Values

| Event | Reward |
|-------|--------|
| Reaching the goal | +10.0 |
| Every action taken | -0.001 |
| Hitting a wall | -0.01 additional |
| Reaching the time limit without the goal | -1.0 |
| Revisiting a previously visited cell | 0 (no penalty) |

These values are the original design values (+100 / -0.01 / -0.1 / -10) multiplied uniformly by 0.1. Because the scaling is uniform, all ratios between rewards, and therefore the optimal behavior, are unchanged; the smaller scale keeps the critic's `value_loss` magnitudes in a range where on-policy PPO trains stably (Sections 8.4 and 9.2).

### 4.2 Reward Rules

- **Goal reward:** +10.0, once per episode.
- **Step penalty:** -0.001 per action, encouraging shorter paths.
- **Wall collision:** an additional -0.01; the agent stays in place.
- **Timeout penalty:** -1.0 when the episode is truncated at 300 steps.
- **Revisits:** not penalized.

### 4.3 Fair Comparison Between Agents

All three agents use exactly the same reward function in all three field-of-view conditions. There is no revisit penalty and no visited-cell information in the reward or observation, so any reduction in revisits must come from the agent's own memory.

### 4.4 Sparse-Reward Risk

The reward is sparse (a large reward only at the goal). If a pilot run (Stage 6) shows that no agent learns within the budget, the first remedies are (a) a larger timestep budget or (b) a higher entropy coefficient. Reward shaping is a last resort, and any change must be applied identically to all agents and documented as a design change. The random goal (Section 2.1) makes the task harder than a fixed goal, so lower absolute success rates are expected; lowering `min_goal_path_length` is also a valid first remedy if the pilot fails.

**Pilot outcome (Stage 6).** On the original 15 × 15 maze the pilot showed that the reward was too sparse for stable on-policy PPO within 500,000 steps, and the recurrent agent with a shared actor–critic LSTM collapsed to 0.00 success. The remedies applied, identically to all agents, were: a smaller 11 × 11 maze with `min_goal_path_length: 6`, a uniform 0.1× rescaling of all rewards (ratios unchanged, so this is not reward shaping), 16 parallel training environments with shorter rollouts (`n_steps = 128` per env), and separate actor and critic LSTMs for the recurrent agent (Section 6.4). All changes are listed in Section 8.4.

---

## 5. Train, Validation and Test Split

To test whether agents learn general strategies rather than memorize layouts, the environment uses three strictly separated sets of maze seeds.

### 5.1 Disjoint Seed Ranges

| Split | Seed Range | Number of Mazes | Purpose |
|-------|-----------|-----------------|---------|
| Train | 0 – 1,999 | 2,000 | Training (`train.py`) |
| Validation | 10,000 – 10,099 | 100 | Hyperparameter tuning (`base.yaml`) and best-checkpoint selection |
| Test | 20,000 – 20,099 | 100 | Final unbiased evaluation (`evaluate.py`) |

The wide gaps between ranges leave room to expand a split without seed overlap. Seed ranges alone are not enough on the 11 × 11 maze, where different seeds can produce the same (grid, goal) layout, so layout overlap between splits is checked separately (Section 5.5); this is also why the training pool was reduced from 10,000 to 2,000 mazes.

### 5.2 Training Maze Sampling

Each training episode samples a maze seed uniformly from 0 – 1,999. With 2,000 distinct training mazes, an agent still rarely sees the same layout twice in a short span, which pushes it toward generalizable behavior. The pool was reduced from 10,000 because, on the smaller 11 × 11 maze space, a larger pool produced duplicate (grid, goal) layouts shared with the validation set (Section 5.5).

### 5.3 Validation Usage

- **Hyperparameter tuning:** shared parameters in `configs/base.yaml` (learning rate, batch size, `n_steps`, total timesteps) are tuned using validation performance only.
- **Best-checkpoint selection:** during training the model is evaluated on the 100 validation mazes every `eval_freq` timesteps (default 25,000). The checkpoint with the highest validation success rate (ties broken by lower mean steps) is saved as the **best checkpoint**. Validation rollouts use the same policy mode as the final test evaluation (stochastic, `evaluation.deterministic: false`, see 5.4).

For the Stack Agent, the validation environment must use the same `VecFrameStack` wrapper as the training environment. For the LSTM Agent, validation rollouts must track `lstm_states` and `episode_starts` (see 6.4).

### 5.4 Test Evaluation Protocol

`evaluate.py` measures final performance on the 100 unseen test mazes (20,000 – 20,099):

- **Model used: the best-validation checkpoint** `runs/models/<run_id>.zip`. The last-timestep model is saved separately as `<run_id>_final.zip` for reference only and is not used for reported results.
- **Stochastic policy** (`evaluation.deterministic: false`: actions are sampled from the policy), 1 episode per test maze: 100 episodes per model. This matches the validation rollouts used for checkpoint selection and stops memoryless (basic) policies from getting stuck in trivial deterministic loops, where the same local observation always produces the same action. Action sampling is seeded with the run seed, so re-running the evaluation reproduces the same results.
- **Identical benchmark:** all 27 models are tested on the same 100 mazes.
- **Strict isolation:** test mazes are never used in training, tuning or model selection.

### 5.5 Overlap Prevention and Verification

`tests/test_maze.py` automatically verifies that:

1. Train, validation and test seed sets are disjoint, **and no (grid, goal) layout appears in more than one split** (zero layout overlap, checked by comparing the grid and goal of every train, validation and test maze).
2. The same seed always reproduces the same grid, start and goal.
3. Every validation and test maze is solvable and has a valid shortest path.
4. Every maze's goal is a logical cell different from the start, with a shortest path of at least `min_goal_path_length` (or the documented farthest-cell fallback), and the same seed always yields the same goal.
5. `n_val_mazes` in `base.yaml` equals the size of the validation seed range.

---

## 6. The Three Agents

All agents use Proximal Policy Optimization (PPO), the same 11 × 11 environment, the same reward function and the same field of view. They are built through one factory, `build_agent(name, env)` in `src/agents.py`, using `stable-baselines3` (`PPO`) and `sb3-contrib` (`RecurrentPPO`).

### 6.1 Agent Comparison Overview

| Agent | Algorithm | Policy Class | Wrapper | Flattened Input Dim (3×3 / 5×5 / 7×7) | Memory Mechanism |
|-------|-----------|--------------|---------|---------------------------------------|------------------|
| Basic | PPO | `MlpPolicy` | None | 9 / 25 / 49 | None (current observation only) |
| Stack | PPO | `MlpPolicy` | `VecFrameStack(n_stack=4)` | 36 / 100 / 196 | Sliding window of the last 4 frames |
| LSTM | RecurrentPPO | `MlpLstmPolicy` | None | 9 / 25 / 49 | Learned recurrent hidden state (separate actor and critic LSTMs) |

### 6.2 Basic Agent (PPO)

The memoryless baseline: standard PPO with `MlpPolicy`, input is the flattened current V × V observation. It establishes the performance achievable without temporal memory.

### 6.3 Stack Agent (PPO + Frame Stacking)

Standard PPO with `MlpPolicy`, wrapped with `VecFrameStack(n_stack=4)`. The 4 most recent observations are concatenated and flattened to length 36 / 100 / 196. At the start of an episode, missing frames are zero-padded; because `0` is reserved for padding (Section 3.3), the agent can tell padding from real cells. Information older than 4 steps is discarded. This tests whether short-term context (for example, knowing where it just came from) is enough.

### 6.4 LSTM Agent (Recurrent PPO)

`RecurrentPPO` with `MlpLstmPolicy`. The input is the flattened current observation plus the previous LSTM hidden and cell states. The hidden state persists within an episode and resets at episode boundaries. This tests whether learned long-term memory yields more systematic exploration, fewer revisits and higher success.

**LSTM configuration.** The policy is built with `shared_lstm=False` and `enable_critic_lstm=True`, so the actor and the critic each have their own LSTM. With a shared LSTM, critic value updates overwrote the spatial memory the actor relied on and caused a 0.00-success policy collapse in the pilot (Section 8.4).

**Evaluation note:** in `evaluate.py` (and in validation during training) the rollout loop must track `lstm_states` and `episode_starts` and call:

```python
model.predict(obs, state=lstm_states, episode_start=episode_starts, deterministic=False)  # evaluation.deterministic
```

with `lstm_states = None` and `episode_starts = True` at the start of each maze, so memory carries across steps within a maze and resets between mazes.

### 6.5 Shared Hyperparameters and Fair Comparison

All agents load identical base hyperparameters from `configs/base.yaml`:

| Parameter | Value |
|-----------|-------|
| Learning rate | 3e-4 |
| `N_ENVS` (parallel training environments) | 16 |
| `n_steps` (rollout length) | 128 per env (16 × 128 = 2,048 steps per rollout) |
| Batch size | 512 |
| Update epochs | 4 |
| `gamma` | 0.99 |
| `gae_lambda` | 0.95 |
| Clip range | 0.2 |
| Entropy coefficient | 0.01 |
| MLP layers | `[64, 64]` |
| LSTM (LSTM agent only) | `lstm_hidden_size: 64`, `n_lstm_layers: 1`, `shared_lstm: False`, `enable_critic_lstm: True` |

These values were tuned on the validation pilot and are shared identically by all three agents. Splitting the rollout over 16 environments with 128 steps each keeps the total rollout at 2,048 steps while giving each update more independent maze trajectories and shortening the sequences used for backpropagation through time in the LSTM updates.

Each agent is trained on all 3 field-of-view sizes and 3 run seeds (9 runs per agent, 27 total). Best checkpoints are saved as `.zip` files in `runs/models/`.

---

## 7. Experiment Grid (27 Runs)

The experiment is a full factorial grid: 3 agents × 3 field-of-view sizes × 3 run seeds = 27 training runs.

### 7.1 Experimental Factors

| Factor | Values | Role |
|--------|--------|------|
| Agent architecture | `basic`, `stack`, `lstm` | Independent variable (memory mechanism) |
| Field of view | 3 × 3, 5 × 5, 7 × 7 | Independent variable (observability) |
| Run seed | 0, 1, 2 | Replication, to measure variance |
| Maze size | 11 × 11 (5 × 5 logical) | Controlled constant |
| Max episode length | 300 steps | Controlled constant |
| Training budget | 500,000 timesteps per run (configurable in `configs/base.yaml`) | Controlled constant |
| Parallel training environments | 16 per run (`N_ENVS`) | Controlled constant |

### 7.2 Complete Run Matrix

Every run trains one model from scratch. Naming convention: `<agent>_v<view>_seed<seed>`.

- Config: `configs/exp_<agent>_v<view>_seed<seed>.yaml`
- Best checkpoint (used for evaluation): `runs/models/<agent>_v<view>_seed<seed>.zip`
- Final checkpoint (reference only): `runs/models/<agent>_v<view>_seed<seed>_final.zip`
- Logs: `runs/logs/<agent>_v<view>_seed<seed>/training_log.csv`

| Agent | View | Seed 0 | Seed 1 | Seed 2 |
|-------|------|--------|--------|--------|
| Basic (PPO) | 3 × 3 | `basic_v3_seed0` | `basic_v3_seed1` | `basic_v3_seed2` |
| Stack (PPO + 4-frame) | 3 × 3 | `stack_v3_seed0` | `stack_v3_seed1` | `stack_v3_seed2` |
| LSTM (RecurrentPPO) | 3 × 3 | `lstm_v3_seed0` | `lstm_v3_seed1` | `lstm_v3_seed2` |
| Basic (PPO) | 5 × 5 | `basic_v5_seed0` | `basic_v5_seed1` | `basic_v5_seed2` |
| Stack (PPO + 4-frame) | 5 × 5 | `stack_v5_seed0` | `stack_v5_seed1` | `stack_v5_seed2` |
| LSTM (RecurrentPPO) | 5 × 5 | `lstm_v5_seed0` | `lstm_v5_seed1` | `lstm_v5_seed2` |
| Basic (PPO) | 7 × 7 | `basic_v7_seed0` | `basic_v7_seed1` | `basic_v7_seed2` |
| Stack (PPO + 4-frame) | 7 × 7 | `stack_v7_seed0` | `stack_v7_seed1` | `stack_v7_seed2` |
| LSTM (RecurrentPPO) | 7 × 7 | `lstm_v7_seed0` | `lstm_v7_seed1` | `lstm_v7_seed2` |

### 7.3 Training Execution Protocol

All 27 runs are launched through `train.py` with identical base hyperparameters from `configs/base.yaml`:

- **Controlled seeding:** the run seed (0, 1 or 2) initializes Python `random`, NumPy, PyTorch, the training-maze sampler and the PPO policy weights.
- **Training maze sampling:** every episode draws a maze uniformly from the training split (0 – 1,999).
- **Parallel environments:** each run collects experience from `N_ENVS = 16` environment copies (128 steps each per rollout). This is separate from the number of runs that `run_grid.sh` executes in parallel.
- **Validation monitoring:** every `eval_freq` timesteps the model is evaluated on the 100 validation mazes with its assigned field of view; the best checkpoint is saved.
- **Logging:** each run writes its own `runs/logs/<run_id>/training_log.csv`. Per-run files (instead of one shared CSV) allow several runs to execute **in parallel** without write conflicts. `analyze.py` merges them.

### 7.4 Evaluation and Aggregation Protocol

Once training finishes, `evaluate.py` runs the final benchmark:

- **Total test episodes:** 27 models × 100 test mazes = **2,700 episodes** (900 per view size).
- **Per-run summary:** one row per model in `results/summary.csv`, plus a per-episode file `results/episodes.csv` (one row per model per maze) used for bootstrap confidence intervals and statistical tests.
- **Cross-seed aggregation:** results are grouped by (agent, view) into 9 configurations and reported as mean ± standard deviation across the 3 run seeds, **always alongside the per-seed values**.
- Evaluation is run sequentially (it is fast), so `summary.csv` is never written concurrently.

---

## 8. Step-by-Step Pipeline

### 8.1 Project Directory Structure

```
forgetful-explorer/
│
├── README.md                  # Goal, setup, how to run, results, license
├── requirements.txt           # Packages with pinned versions
├── .gitignore                 # Ignore runs/ and cache files
│
├── configs/                   # Experiment settings (YAML), used with --config
│   ├── base.yaml              # Shared settings: hyperparameters, maze size, seeds, rewards
│   ├── exp_basic_v3_seed0.yaml
│   ├── exp_basic_v3_seed1.yaml
│   ├── exp_basic_v3_seed2.yaml
│   ├── ...                    # Same pattern for views 5 and 7, and for stack and lstm
│   └── exp_lstm_v7_seed2.yaml # Total: 3 agents x 3 views x 3 seeds = 27 files
│
├── src/
│   ├── env/
│   │   ├── maze.py            # Seed-based maze generation, solvability, BFS shortest path
│   │   │                      # Knows nothing about agents
│   │   └── maze_env.py        # Gymnasium env: rules, rewards, partial view
│   │                          # reset(), step(action) -> obs, reward, terminated, truncated, info
│   ├── agents.py              # build_agent(name, env): basic / stack / lstm
│   ├── baselines.py           # Random agent and wall-follower reference policies
│   ├── train.py               # Trains ONE agent from ONE config
│   │                          # Saves best + final models, writes per-run training log
│   ├── evaluate.py            # Tests ONE trained agent on the 100 test mazes
│   │                          # Writes ONE row to results/summary.csv (replace if exists)
│   │                          # Writes per-maze rows to results/episodes.csv
│   └── analyze.py             # PLANNED (runs after all evaluations): merges logs, reads
│                              # summary/episodes, makes plots and statistics
│
├── scripts/
│   ├── make_configs.py        # Generates the 27 exp_*.yaml files from a template
│   ├── smoke_test.sh          # ~1-minute train + evaluate check
│   ├── pilot.sh               # Pilot: one view (5x5), seed 0, all 3 agents, short budget
│   └── run_grid.sh            # Runs all 27 experiments (supports N parallel workers)
│
├── tests/
│   ├── test_maze.py           # Solvable mazes, reproducibility, no train/val/test overlap
│   └── test_env.py            # Observation shapes, encoding, wall collisions,
│                              # partial-view restrictions (no information leakage)
│
├── docs/
│   ├── design.md              # THIS DOCUMENT (9 sections)
│   │                          # 1. Goal and research question
│   │                          # 2. Environment
│   │                          # 3. Observation
│   │                          # 4. Reward
│   │                          # 5. Train / validation / test split
│   │                          # 6. Three agents
│   │                          # 7. Experiment grid (27 runs)
│   │                          # 8. Step-by-step pipeline
│   │                          # 9. Metrics and expected results
│   └── report/                # Final report and presentation slides
│
├── results/
│   ├── summary.csv            # ONE row per experiment (27 rows)
│   └── episodes.csv           # ONE row per (experiment, test maze): 2,700 rows
│
├── figures/                   # Generated by analyze.py after evaluation (planned)
│   ├── agent_comparison.png
│   ├── view_size_effect.png
│   ├── heatmap_lstm.png
│   └── learning_curves.png
│
└── runs/                      # Training artifacts (not pushed to GitHub)
    ├── models/                # 27 best checkpoints + 27 final checkpoints
    │   ├── basic_v3_seed0.zip
    │   ├── basic_v3_seed0_final.zip
    │   └── ...
    └── logs/
        └── <run_id>/training_log.csv
            # timestep, episode_reward, policy_loss, value_loss, val_success_rate
```

### 8.2 Pipeline Stages

Each stage builds on the previous one. All runs are driven by YAML configs (`--config`) so every model and result row can be reproduced on a local machine.

**Stage 1: Local setup and YAML configuration**

1. Create a Python virtual environment and install pinned packages from `requirements.txt` (`gymnasium`, `stable-baselines3`, `sb3-contrib`, `torch`, `numpy`, `pandas`, `matplotlib`, `pytest`, `pyyaml`).
2. Configure `.gitignore` to exclude `runs/` and caches, while keeping `configs/`, `results/` and `figures/` tracked.
3. Define shared hyperparameters, maze dimensions (11 × 11, 5 × 5 logical), step limit (300), reward values (Section 4.1), goal settings (`goal_mode`, `min_goal_path_length: 6`), `eval_freq`, the evaluation policy mode (`evaluation.deterministic: false`), the parallel-environment and PPO settings of Section 6.5, and the disjoint seed splits (train 0 – 1,999) in `configs/base.yaml`. The config loader validates them: `view` in {3, 5, 7}, disjoint split ranges, `n_val_mazes` equal to the validation range size, positive `max_steps`, and start on odd coordinates.
4. Generate the 27 experiment files `configs/exp_<agent>_v<view>_seed<seed>.yaml` with `scripts/make_configs.py`. Each overrides only `agent` (`basic`, `stack`, `lstm`), `view` (3, 5, 7) and `seed` (0, 1, 2).

**Stage 2: Maze generator (`src/env/maze.py`)**

1. Implement seed-based Recursive Backtracking generation (5 × 5 logical maze on an 11 × 11 grid), decoupled from agent and RL logic.
2. Add solvability verification, BFS shortest-path computation and seed-derived goal selection (random logical cell at least `min_goal_path_length` grid steps from the start; fallback: the farthest cell).
3. Verify with `tests/test_maze.py`: identical seeds give identical layouts and goals, all mazes are solvable, goals satisfy the minimum distance, and train/validation/test seed sets have zero overlap, with zero shared (grid, goal) layouts across splits.

**Stage 3: Partially observable environment (`src/env/maze_env.py`)**

1. Implement the Gymnasium environment with `reset()` and `step(action)` and configurable view size (3, 5 or 7).
2. Enforce movement rules, the observation encoding of Section 3.3, boundary-wall padding inside the view window, the Section 4 rewards, and termination (goal) / truncation (300 steps).
3. Record per-cell visit counts in `info` for exploration metrics.
4. Verify with `tests/test_env.py`: observation shapes match the view size, encoding values are in `{1,2,3,4}` (never 0), wall collisions behave correctly, and **two different mazes that look identical locally produce identical observations** (no information leakage).

**Stage 4: Reference baselines (`src/baselines.py`)**

1. Implement a **random agent** and a **hand-coded wall-follower** (left- or right-hand rule).
2. Run both on the validation mazes. The random agent gives a floor; the wall-follower gives a practical ceiling (a wall-follower solves any perfect maze), and shows whether 300 steps is sufficient.
3. Report these as reference rows in the final tables.

**Stage 5: Agent factory (`src/agents.py`)**

Implement `build_agent(name, env)` for all three architectures from `configs/base.yaml`:

- `basic`: `PPO` (`MlpPolicy`)
- `stack`: `PPO` (`MlpPolicy`) with `VecFrameStack(n_stack=4)` on both the training and validation environments
- `lstm`: `RecurrentPPO` (`MlpLstmPolicy`) with separate actor and critic LSTMs (`shared_lstm=False`, `enable_critic_lstm=True`)

All three agents train on `N_ENVS = 16` parallel environments (Section 6.5).

**Stage 6: Unit tests, smoke test and pilot**

1. Run `pytest tests/`; all 28 tests must pass.
2. Run `scripts/smoke_test.sh`: a 2,048-step end-to-end `train.py` + `evaluate.py` run confirming config loading, checkpoint saving and CSV writing.
3. **Time estimate:** time a 20,000-step run for each agent type and extrapolate to 500,000 steps × 27 runs. Include validation time (20 quizzes of 100 mazes per run); if it is too slow, raise `eval_freq` to 50,000. Decide how many parallel workers to use in `run_grid.sh`.
4. **Pilot (`scripts/pilot.sh`):** train all three agents at 5 × 5 with seed 0 and check that validation success rises above the random baseline. If nothing learns, apply the remedies in Section 4.4 **before** launching the grid.
5. **Record the pilot outcome.** Document the pilot findings and the design changes they led to (Section 8.4). Locked validation success rates from the final pilot at 3 × 3 and 5 × 5, per agent: **[TODO: insert from the pilot logs]**.

**Stage 7: 27-run training grid (`src/train.py`, `scripts/run_grid.sh`)**

1. `src/train.py --config configs/exp_<agent>_v<view>_seed<seed>.yaml` trains one agent on training-split mazes, saves the best-validation checkpoint to `runs/models/<run_id>.zip` and the last model to `runs/models/<run_id>_final.zip`, and writes `runs/logs/<run_id>/training_log.csv`.
2. `scripts/run_grid.sh` loops over all 27 configs, optionally with N parallel workers. Because each run writes only to its own log folder, parallel execution is safe.

**Stage 8: Stochastic evaluation (`src/evaluate.py`)**

1. Run `src/evaluate.py --config configs/exp_<run_id>.yaml` for each best checkpoint on the 100 test mazes (stochastic policy, `evaluation.deterministic: false`, seeded sampling), tracking and resetting LSTM states per maze for `lstm` models.
2. Each run writes one row to `results/summary.csv` and 100 rows to `results/episodes.csv`.
3. If a row with the same (agent, view, seed) exists, it is replaced in place, so re-evaluating never creates duplicates.
4. Run evaluations sequentially.

**Stage 9: Aggregation and figures (`src/analyze.py`, planned: runs after evaluation)**

This stage is deferred until `results/summary.csv`, `results/episodes.csv` and all 27 training logs exist.

1. Merge all per-run training logs and read `results/summary.csv` and `results/episodes.csv`.
2. Compute mean ± std across seeds 0, 1, 2 for each (agent, view) pair, plus per-seed values and bootstrap 95% confidence intervals over test mazes.
3. Run pairwise comparisons (e.g., lstm vs stack, stack vs basic at each view) with a bootstrap or Mann-Whitney test on per-maze results.
4. Export the figures to `figures/` for Section 9 and `docs/report/`.

### 8.3 Verification Checks

| Phase | Command or Artifact | Pass Condition |
|-------|--------------------|----------------|
| Core environment (Stages 2–3) | `pytest tests/` | All 28 tests pass, 0 failures |
| Baselines (Stage 4) | wall-follower on validation mazes | Success rate ≈ 100%; random agent clearly lower |
| Dry run (Stage 6) | `bash scripts/smoke_test.sh` | 2,048-step end-to-end run completes in about 1–2 minutes, saves a test `.zip`, writes clean CSV rows |
| Pilot (Stage 6) | `scripts/pilot.sh` | Validation success rises above the random baseline for at least one agent |
| Full grid (Stage 7) | `runs/models/`, `runs/logs/` | Exactly 27 best checkpoints (seeds 0, 1, 2 across 3 agents and 3 views), 27 `_final` checkpoints and 27 valid log files |
| Evaluation (Stage 8) | `results/summary.csv`, `results/episodes.csv` | Exactly 27 unique summary rows (no duplicate `(agent, view, seed)`, no missing values except documented `NaN`s) and 2,700 episode rows |
| Analysis (Stage 9, planned) | `figures/` | Run only after Stage 8 (all 27 logs and both CSVs exist); all four figures generated without errors |



---

## 9. Metrics and Expected Results

### 9.1 Evaluation Metrics (`results/summary.csv`)

`evaluate.py` evaluates each best checkpoint with the stochastic policy (Section 5.4) on the 100 unseen test mazes and writes one row per experiment (27 rows):

| Column | Type | Definition | Interpretation |
|--------|------|------------|----------------|
| `agent` | string | `basic`, `stack` or `lstm` | Experimental factor 1 |
| `view` | int | 3, 5 or 7 | Experimental factor 2 |
| `seed` | int | 0, 1 or 2 | Replication index |
| `success_rate` | float (0–1) | solved episodes / 100 test episodes, within 300 steps | Primary metric; higher is better |
| `steps_to_goal` | float | Mean steps to reach the goal across solved episodes (`NaN` if none solved) | Navigation speed without timeout distortion; lower is better |
| `path_efficiency` | float (0–1) | Mean of `shortest_path_length / steps_taken` across solved episodes (`NaN` if none solved) | 1.0 is optimal; lower means wandering or backtracking |
| `revisit_rate` | float (0–1) | Mean over **all** test episodes of (steps landing on an already-visited cell) / (total steps) | Exploration behavior; lower means less redundant movement (tests H3) |
| `unique_cells_visited` | float | Mean number of distinct cells visited per episode, over all episodes | Exploration coverage |

**Reporting convention:** `steps_to_goal` and `path_efficiency` are conditioned on solved episodes, so they must always be read together with `success_rate`. An agent that solves 5% of mazes quickly does not outperform one that solves 85% with moderate backtracking.

`results/episodes.csv` has one row per (run, maze) with `agent, view, seed, maze_seed, solved, steps, shortest_path_length, revisit_rate, unique_cells`, which supports confidence intervals and significance tests.

### 9.2 Training Diagnostics (`runs/logs/<run_id>/training_log.csv`)

Each run logs periodic records to verify learning stability and sample efficiency:

| Column | Type | Purpose | Healthy Training Signal |
|--------|------|---------|-------------------------|
| `timestep` | int | Cumulative environment steps | Increases monotonically up to the budget |
| `episode_reward` | float | Rolling mean episodic return | Trends upward and stabilizes; shows whether lstm learns slower at first before overtaking others |
| `policy_loss` | float | PPO clipped surrogate loss | Small and bounded, no persistent divergence |
| `value_loss` | float | Critic MSE loss | Decreases as return predictions improve; spikes indicate reward instability. With the +10.0 goal reward scale, healthy values stay roughly within **[TODO: insert range from the pilot]** |
| `val_success_rate` | float | Success rate on the 100 validation mazes (logged every `eval_freq`) | Rises over training; used for best-checkpoint selection |

`agent`, `view` and `seed` are encoded in the folder name and added as columns when `analyze.py` merges the files.

### 9.3 Statistical Aggregation and Generated Figures (`src/analyze.py`)

(Planned: `analyze.py` runs only after Stage 8 has produced `results/summary.csv`, `results/episodes.csv` and all 27 training logs.) `analyze.py` groups the 27 rows into 9 (agent, view) configurations and computes mean and standard deviation across seeds 0, 1, 2 for `success_rate`, `steps_to_goal`, `path_efficiency`, `revisit_rate` and `unique_cells_visited`, together with per-seed values and bootstrap confidence intervals. It also reports `success_rate` by shortest-path-length bucket (short, medium, long: terciles of `shortest_path_length` over the test mazes) to show where memory helps most. It exports:

| Output File | Data Source | Visualization | Question Answered |
|-------------|-------------|---------------|-------------------|
| `figures/agent_comparison.png` | `results/summary.csv` | Grouped bar chart (mean ± std across seeds, per-seed points overlaid) comparing basic, stack, lstm | Which memory mechanism generalizes best to unseen mazes? |
| `figures/view_size_effect.png` | `results/summary.csv` | Line plot with error bars of `success_rate` and `path_efficiency` across view = 3, 5, 7 for each agent | How much does a wider view help, and where does memory matter most? |
| `figures/heatmap_lstm.png` | Evaluated lstm rollouts on a representative unseen test maze | 2D visitation-frequency heatmap over the 11 × 11 layout (with the basic agent on the same maze for contrast) | Does the lstm agent explore systematically and back out of dead ends cleanly, or get trapped in loops? |
| `figures/learning_curves.png` | per-run training logs | `episode_reward` and `val_success_rate` vs. timestep, mean ± std across seeds | Sample efficiency and training stability |

### 9.4 Expected Results (Pre-Experiment Hypotheses)

These are hypotheses to be tested, not observed outcomes. Labels match Section 1.5.

1. **H1: Memory helps (stack, lstm > basic).** The basic agent relies solely on the current local frame and suffers from perceptual aliasing (different corridors and junctions produce identical observations), causing oscillation and many 300-step timeouts.
2. **H2: lstm > stack.** The stack agent (4-frame history) encodes recent motion and avoids immediate back-and-forth loops and short dead ends, but forgets visited branches once they leave the 4-step window. The lstm agent retains state across the whole episode, enabling systematic backtracking from long dead ends and the highest `success_rate` and `path_efficiency`. On the 11 × 11 grid this separation is expected to be sharpest at 3 × 3: at 5 × 5 and 7 × 7 the view covers most of the 9 × 9 interior, so stack can be competitive with lstm.
3. **H3: Exploration efficiency.** On unseen test mazes, a well-trained lstm agent should show a lower `revisit_rate` than basic, and in `heatmap_lstm.png` at most ~2 visits per dead-end cell (one entry pass, one exit pass), versus high-density oscillation hotspots for memoryless agents.
4. **H4: Memory × observability interaction.** The advantage of memory-based agents over basic is largest at view = 3 (severe partial observability where reactive policies fail most) and narrower at view = 7 (where local context resolves many ambiguities).
5. **H5: View-size gain (7 × 7 > 5 × 5 > 3 × 3).** Larger views reveal walls and junctions earlier, reducing aliasing, raising `success_rate` and lowering `steps_to_goal` for all agents.

**Expected relative performance matrix**

| View | Agent | Expected `success_rate` | Expected `steps_to_goal` | Expected `path_efficiency` | Expected dominant behavior |
|------|-------|-------------------------|--------------------------|----------------------------|----------------------------|
| 3 × 3 | basic | Low | High (near step cap) | Low | Severe aliasing; frequent back-and-forth loops |
| 3 × 3 | stack | Low–Moderate | Moderate–High | Low–Moderate | Escapes 1–2 cell loops; stalls in deeper dead ends |
| 3 × 3 | lstm | Moderate–High | Moderate | Moderate–High | Systematic exploration and dead-end backtracking |
| 5 × 5 | basic | Low–Moderate | High | Low–Moderate | Navigates open turns; still loops at symmetric junctions |
| 5 × 5 | stack | Moderate | Moderate | Moderate | Smooth local wall-following; occasional revisits |
| 5 × 5 | lstm | High | Low–Moderate | High | Consistent solving with minimal redundant traversal |
| 7 × 7 | basic | Moderate | Moderate | Moderate | Local context prevents most short-range loops |
| 7 × 7 | stack | Moderate–High | Low–Moderate | Moderate–High | Strong local lookahead; approaches lstm on simpler mazes |
| 7 × 7 | lstm | Highest | Lowest | Highest | Near-optimal corridor selection, fast recovery from dead ends |

Because of the small 11 × 11 maze, the stack and lstm rows at 5 × 5 and 7 × 7 are expected to be close; the clearest lstm > stack gap is expected at 3 × 3.

Reference rows (random agent, wall-follower) from Stage 4 are reported next to this matrix.

### 9.5 Diagnostic Sanity Checks for Unexpected Results

If results deviate sharply from the hypotheses, check these implementation issues before interpreting findings:

| Unexpected Observation | Likely Cause to Check |
|------------------------|-----------------------|
| `basic` matches `lstm` at view = 3 | Coordinate or goal-position leakage in `maze_env.py`, or train/test seed overlap in `maze.py` |
| `lstm` underperforms `stack` across all views | Missing hidden-state resets or `episode_starts` handling in `evaluate.py`, insufficient timesteps, or `n_steps` too short for RecurrentPPO |
| `stack` underperforms `basic` | Frame stack not applied to the validation/evaluation environment, or padding value colliding with a real cell code |
| High variance across seeds 0, 1, 2 | Learning rate too high, reward scale imbalance, or too few test mazes |
| No agent beats the random baseline | Sparse-reward problem: see Section 4.4 and the pilot in Stage 6 |
| `path_efficiency` > 1.0 | Bug in shortest-path calculation (`maze.py`) or step counting (`maze_env.py`); note the shortest path must be in **grid steps**, consistent with the 2-step logical stride |
| Wall-follower fails some mazes | Bug in maze generation (not perfect/connected) or in the wall-follower |
| `basic` is surprisingly strong at all views | Goal not random (`goal_mode` still `fixed`), or goal too close to the start (check `min_goal_path_length`) |