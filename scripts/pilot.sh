#!/usr/bin/env bash
# scripts/pilot.sh
# Stage 6 Pilot:
#   1. Evaluates the RandomAgent baseline on the 100 validation mazes (5x5).
#   2. Trains all 3 agents (basic, stack, lstm) at view=5, seed=0 sequentially
#      on a short budget (default 100,000 steps) into runs/pilot/.
#   3. Times each agent and extrapolates wall-clock time for the full 27-run grid
#      (500,000 steps x 9 runs per agent).
#   4. Checks whether validation success rises above the random baseline.
#   5. Archives runs/pilot/ into runs/pilot.zip (disable with MAKE_ZIP=0).
#
# Note: Test mazes (20000-20099) are intentionally NOT touched in the pilot.
#
# Usage:
#   bash scripts/pilot.sh
#   TIMESTEPS=50000 EVAL_FREQ=25000 bash scripts/pilot.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-$(command -v python3 || command -v python)}"
VIEW="${VIEW:-5}"
SEED="${SEED:-0}"
TIMESTEPS="${TIMESTEPS:-100000}"
EVAL_FREQ="${EVAL_FREQ:-25000}"
FULL_BUDGET="${FULL_BUDGET:-500000}"

PILOT_DIR="${PILOT_DIR:-runs/pilot}"
PILOT_MODELS="$PILOT_DIR/models"
PILOT_LOGS="$PILOT_DIR/logs"
PILOT_ZIP="${PILOT_ZIP:-runs/pilot.zip}"
MAKE_ZIP="${MAKE_ZIP:-1}"

AGENTS=(basic stack lstm)

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

mkdir -p "$PILOT_MODELS" "$PILOT_LOGS"

echo "============================================================"
echo " Pilot Run | view=${VIEW}x${VIEW} seed=${SEED} timesteps=${TIMESTEPS} eval_freq=${EVAL_FREQ}"
echo " Output    : $PILOT_DIR"
echo "============================================================"

# 1. Measure RandomAgent validation baseline on the same 100 val mazes
echo ""
echo "[baseline] Evaluating RandomAgent on validation split (${VIEW}x${VIEW})..."
RANDOM_SR="$("$PYTHON" - "$VIEW" <<'PY'
import sys, yaml
from src.baselines import build_baseline, evaluate_baseline
from src.env.maze import split_seeds
from src.env.maze_env import MazeEnv

view = int(sys.argv[1])
with open("configs/base.yaml", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

env = MazeEnv(cfg, split="val", view_size=view)
val_seeds = list(split_seeds(cfg, "val"))
res = evaluate_baseline(build_baseline("random", seed=0), env, val_seeds, max_steps=int(cfg["maze"]["max_steps"]))
env.close()
print(f"{res['success_rate']:.4f}")
PY
)"
echo "[baseline] RandomAgent val_success_rate = ${RANDOM_SR}"

# 2. Train basic, stack, lstm sequentially for clean timing
TIMINGS_FILE="$PILOT_DIR/timings.csv"
echo "agent,view,seed,timesteps,seconds" > "$TIMINGS_FILE"

for agent in "${AGENTS[@]}"; do
    run_id="${agent}_v${VIEW}_seed${SEED}"
    cfg="configs/exp_${run_id}.yaml"
    if [[ ! -f "$cfg" ]]; then
        echo "ERROR: Missing config file: $cfg" >&2
        exit 1
    fi

    echo ""
    echo "------------------------------------------------------------"
    echo "[pilot] Training $run_id ($TIMESTEPS steps)..."
    echo "------------------------------------------------------------"
    t0="$(date +%s)"
    "$PYTHON" src/train.py \
        --config "$cfg" \
        --total-timesteps "$TIMESTEPS" \
        --eval-freq "$EVAL_FREQ" \
        --models-dir "$PILOT_MODELS" \
        --logs-dir "$PILOT_LOGS"
    t1="$(date +%s)"
    elapsed=$((t1 - t0))
    echo "${agent},${VIEW},${SEED},${TIMESTEPS},${elapsed}" >> "$TIMINGS_FILE"
    echo "[pilot] $run_id finished in ${elapsed}s"
done

# 3. Summarize pilot learning signal + full 27-run grid ETA extrapolation
echo ""
"$PYTHON" - "$TIMINGS_FILE" "$PILOT_LOGS" "$RANDOM_SR" "$FULL_BUDGET" <<'PY'
import csv, sys
from pathlib import Path

timings_path = Path(sys.argv[1])
logs_dir = Path(sys.argv[2])
random_sr = float(sys.argv[3])
full_budget = int(sys.argv[4])

rows = list(csv.DictReader(timings_path.open(encoding="utf-8")))

print("============================================================")
print(" PILOT SUMMARY & FULL-GRID TIME ESTIMATE")
print("============================================================")
print(f"Random baseline val_success_rate: {random_sr:.3f}\n")
print(f"{'Agent':<8} {'Pilot Time':>11} {'Best Val SR':>12} {'Final Val SR':>13} {'Est 500k (1 run)':>17}")
print("-" * 66)

total_full_seq_sec = 0.0
best_overall = 0.0

for r in rows:
    agent = r["agent"]
    run_id = f"{agent}_v{r['view']}_seed{r['seed']}"
    sec = float(r["seconds"])
    steps = int(r["timesteps"])
    est_one = sec * (full_budget / steps)
    total_full_seq_sec += est_one * 9  # 3 views x 3 seeds per agent

    log_file = logs_dir / run_id / "training_log.csv"
    val_srs = []
    if log_file.is_file():
        with log_file.open(encoding="utf-8") as f:
            for lr in csv.DictReader(f):
                v = lr.get("val_success_rate", "").strip()
                if v != "":
                    val_srs.append(float(v))
    best_sr = max(val_srs) if val_srs else float("nan")
    last_sr = val_srs[-1] if val_srs else float("nan")
    if val_srs:
        best_overall = max(best_overall, best_sr)

    print(f"{agent:<8} {sec/60:>9.2f} m {best_sr:>12.3f} {last_sr:>13.3f} {est_one/60:>15.1f} m")

print("\nExtrapolated wall-clock time for all 27 runs (9 per agent x {:,} steps):".format(full_budget))
for workers in (1, 2, 4, 8):
    hrs = (total_full_seq_sec / workers) / 3600.0
    print(f"  -j {workers:<2d} worker(s): ~{hrs:.2f} hours")

print("")
if best_overall > random_sr:
    print(f"PASS: Best pilot validation success ({best_overall:.3f}) exceeds random baseline ({random_sr:.3f}).")
else:
    print(
        f"WARNING: No pilot agent beat the random baseline ({random_sr:.3f}). "
        "Review Section 4.4 remedies (budget, ent_coef, min_goal_path_length) before running the full grid."
    )
PY

# 4. Pack pilot runs into .zip
if [[ "$MAKE_ZIP" == "1" ]]; then
    "$PYTHON" - "$PILOT_DIR" "$PILOT_ZIP" <<'PY'
import sys, zipfile
from pathlib import Path
src_dir, zip_path = Path(sys.argv[1]), Path(sys.argv[2])
zip_path.parent.mkdir(parents=True, exist_ok=True)
count = 0
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(src_dir.rglob("*")):
        if p.is_file():
            zf.write(p, arcname=p.relative_to(src_dir.parent))
            count += 1
size_mb = zip_path.stat().st_size / (1024 * 1024)
print(f"\nPacked {count} files -> {zip_path} ({size_mb:.2f} MB)")
PY
fi