#!/usr/bin/env bash
# scripts/smoke_test.sh
# Quick end-to-end check (~1 min): runs train.py (and evaluate.py if present)
# on a tiny timestep budget in an isolated runs/smoke_test/ directory so real
# checkpoints and results are never overwritten.
#
# Usage:
#   bash scripts/smoke_test.sh
#   TIMESTEPS=2048 EVAL_FREQ=2048 bash scripts/smoke_test.sh
#   AGENTS="basic" bash scripts/smoke_test.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-$(command -v python3 || command -v python)}"
VIEW="${VIEW:-3}"
SEED="${SEED:-0}"
TIMESTEPS="${TIMESTEPS:-2048}"
EVAL_FREQ="${EVAL_FREQ:-2048}"
# Space-separated list of agents to verify
AGENTS_STR="${AGENTS:-basic stack lstm}"
read -r -a AGENTS <<< "$AGENTS_STR"

SMOKE_DIR="${SMOKE_DIR:-runs/smoke_test}"
SMOKE_MODELS="$SMOKE_DIR/models"
SMOKE_LOGS="$SMOKE_DIR/logs"
SMOKE_RESULTS="$SMOKE_DIR/results"
SMOKE_ZIP="${SMOKE_ZIP:-runs/smoke_test.zip}"
MAKE_ZIP="${MAKE_ZIP:-1}"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

rm -rf "$SMOKE_DIR"
mkdir -p "$SMOKE_MODELS" "$SMOKE_LOGS" "$SMOKE_RESULTS"

START_ALL="$(date +%s)"
echo "============================================================"
echo " Smoke Test | view=${VIEW}x${VIEW} seed=${SEED} timesteps=${TIMESTEPS} eval_freq=${EVAL_FREQ}"
echo " Agents     : ${AGENTS[*]}"
echo " Output dir : $SMOKE_DIR"
echo "============================================================"

# Build a temporary base.yaml pointing paths into $SMOKE_DIR (for evaluate.py --base)
SMOKE_BASE="$SMOKE_DIR/base_smoke.yaml"
"$PYTHON" - "$SMOKE_BASE" "$SMOKE_MODELS" "$SMOKE_LOGS" "$SMOKE_RESULTS" <<'PY'
import sys, yaml
out_path, models_dir, logs_dir, results_dir = sys.argv[1:5]
with open("configs/base.yaml", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
cfg["paths"]["models_dir"] = models_dir
cfg["paths"]["logs_dir"] = logs_dir
cfg["paths"]["summary_csv"] = f"{results_dir}/summary.csv"
cfg["paths"]["episodes_csv"] = f"{results_dir}/episodes.csv"
with open(out_path, "w", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
PY

# 1. Training check
for agent in "${AGENTS[@]}"; do
    run_id="${agent}_v${VIEW}_seed${SEED}"
    cfg="configs/exp_${run_id}.yaml"
    if [[ ! -f "$cfg" ]]; then
        echo "ERROR: Missing config file: $cfg" >&2
        exit 1
    fi

    echo ""
    echo "[train] $run_id ..."
    t0="$(date +%s)"
    "$PYTHON" src/train.py \
        --config "$cfg" \
        --total-timesteps "$TIMESTEPS" \
        --eval-freq "$EVAL_FREQ" \
        --models-dir "$SMOKE_MODELS" \
        --logs-dir "$SMOKE_LOGS"
    t1="$(date +%s)"
    echo "[train] $run_id finished in $((t1 - t0))s"

    # Verify best checkpoint, final checkpoint, and training log
    best_zip="$SMOKE_MODELS/${run_id}.zip"
    final_zip="$SMOKE_MODELS/${run_id}_final.zip"
    log_csv="$SMOKE_LOGS/${run_id}/training_log.csv"

    for artifact in "$best_zip" "$final_zip" "$log_csv"; do
        if [[ ! -s "$artifact" ]]; then
            echo "ERROR: Expected non-empty artifact missing: $artifact" >&2
            exit 1
        fi
    done

    row_count="$(wc -l < "$log_csv" | tr -d ' ')"
    if [[ "$row_count" -lt 2 ]]; then
        echo "ERROR: Training log has no data rows: $log_csv" >&2
        exit 1
    fi
    echo "  OK: $best_zip, $final_zip, $log_csv ($((row_count - 1)) rows)"
done

# 2. Evaluation check (if src/evaluate.py exists)
echo ""
if [[ -f "src/evaluate.py" ]]; then
    EVAL_HELP="$("$PYTHON" src/evaluate.py --help 2>&1 || true)"
    EVAL_EXTRA_ARGS=()

    if grep -q -- "--models-dir" <<< "$EVAL_HELP"; then
        EVAL_EXTRA_ARGS+=(--models-dir "$SMOKE_MODELS")
        if grep -q -- "--summary-csv" <<< "$EVAL_HELP"; then
            EVAL_EXTRA_ARGS+=(--summary-csv "$SMOKE_RESULTS/summary.csv")
        fi
        if grep -q -- "--episodes-csv" <<< "$EVAL_HELP"; then
            EVAL_EXTRA_ARGS+=(--episodes-csv "$SMOKE_RESULTS/episodes.csv")
        fi
    elif grep -q -- "--base" <<< "$EVAL_HELP"; then
        EVAL_EXTRA_ARGS+=(--base "$SMOKE_BASE")
    else
        echo "WARNING: src/evaluate.py does not expose --models-dir or --base."
        echo "         Skipping evaluation in smoke_test.sh to avoid touching real runs/ or results/."
        echo "         Add --base (like train.py) or --models-dir/--summary-csv/--episodes-csv to evaluate.py."
        EVAL_EXTRA_ARGS=("__SKIP__")
    fi

    if [[ "${EVAL_EXTRA_ARGS[0]:-}" != "__SKIP__" ]]; then
        for agent in "${AGENTS[@]}"; do
            run_id="${agent}_v${VIEW}_seed${SEED}"
            cfg="configs/exp_${run_id}.yaml"
            echo "[eval]  $run_id ..."
            "$PYTHON" src/evaluate.py --config "$cfg" "${EVAL_EXTRA_ARGS[@]}"
        done

        if [[ -s "$SMOKE_RESULTS/summary.csv" ]]; then
            echo "  OK: $SMOKE_RESULTS/summary.csv"
            cat "$SMOKE_RESULTS/summary.csv"
        fi
        if [[ -s "$SMOKE_RESULTS/episodes.csv" ]]; then
            ep_rows="$(($(wc -l < "$SMOKE_RESULTS/episodes.csv" | tr -d ' ') - 1))"
            echo "  OK: $SMOKE_RESULTS/episodes.csv ($ep_rows episode rows)"
        fi
    fi
else
    echo "NOTE: src/evaluate.py not found yet; skipped evaluation step."
fi

# 3. Optional zip bundle of smoke test artifacts
if [[ "$MAKE_ZIP" == "1" ]]; then
    "$PYTHON" - "$SMOKE_DIR" "$SMOKE_ZIP" <<'PY'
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
size_kb = zip_path.stat().st_size / 1024
print(f"\nPacked {count} files -> {zip_path} ({size_kb:.1f} KB)")
PY
fi

END_ALL="$(date +%s)"
echo ""
echo "============================================================"
echo " SMOKE TEST PASSED in $((END_ALL - START_ALL))s"
echo "============================================================"