#!/usr/bin/env bash
# scripts/run_grid.sh
# Runs the full 27-experiment grid (3 agents x 3 views x 3 seeds):
#   Phase 1: Parallel training via src/train.py (-j N workers)
#            -> saves runs/models/<run_id>.zip & <run_id>_final.zip
#            -> saves runs/logs/<run_id>/training_log.csv
#   Phase 2: Sequential deterministic evaluation via src/evaluate.py
#            -> writes results/summary.csv (27 rows) & results/episodes.csv (2,700 rows)
#   Phase 3: Packages runs/ and results/ into a single .zip archive
#
# Usage:
#   bash scripts/run_grid.sh                     # default workers, train + eval + zip
#   bash scripts/run_grid.sh -j 4                # 4 parallel training workers
#   bash scripts/run_grid.sh -j 4 --resume       # skip already-completed training runs
#   bash scripts/run_grid.sh --train-only -j 4   # training + zip only
#   bash scripts/run_grid.sh --eval-only         # sequential evaluation + zip only
#   bash scripts/run_grid.sh --no-zip            # skip final archive zip

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-$(command -v python3 || command -v python)}"

# Default worker count: min(detected CPUs, 4)
DETECTED_CPUS="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 1)"
DEFAULT_JOBS=$(( DETECTED_CPUS < 4 ? DETECTED_CPUS : 4 ))

JOBS="$DEFAULT_JOBS"
RESUME=0
DO_TRAIN=1
DO_EVAL=1
DO_ZIP=1
ZIP_OUT="runs_export.zip"

usage() {
    cat <<EOF
Usage: bash scripts/run_grid.sh [options]

Options:
  -j, --jobs N        Number of parallel training workers (default: $DEFAULT_JOBS)
  --resume            Skip training runs that already have best + final .zip checkpoints
  --train-only        Run training (and zip) only; skip evaluate.py
  --eval-only         Run sequential evaluation (and zip) only; skip train.py
  --no-zip            Do not create the final .zip archive of runs/ and results/
  --zip-out PATH      Output path for the .zip archive (default: runs_export.zip)
  -h, --help          Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -j|--jobs)
            JOBS="$2"
            shift 2
            ;;
        --resume)
            RESUME=1
            shift
            ;;
        --train-only)
            DO_TRAIN=1
            DO_EVAL=0
            shift
            ;;
        --eval-only)
            DO_TRAIN=0
            DO_EVAL=1
            shift
            ;;
        --no-zip)
            DO_ZIP=0
            shift
            ;;
        --zip-out)
            ZIP_OUT="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: Unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

if ! [[ "$JOBS" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: --jobs must be a positive integer, got '$JOBS'" >&2
    exit 1
fi

# Prevent CPU thread oversubscription across parallel workers
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

AGENTS=(basic stack lstm)
VIEWS=(3 5 7)
SEEDS=(0 1 2)

RUN_IDS=()
CONFIGS=()
for view in "${VIEWS[@]}"; do
    for agent in "${AGENTS[@]}"; do
        for seed in "${SEEDS[@]}"; do
            run_id="${agent}_v${view}_seed${seed}"
            cfg="configs/exp_${run_id}.yaml"
            if [[ ! -f "$cfg" ]]; then
                echo "ERROR: Missing config file: $cfg" >&2
                exit 1
            fi
            RUN_IDS+=("$run_id")
            CONFIGS+=("$cfg")
        done
    done
done

TOTAL="${#RUN_IDS[@]}"
mkdir -p runs/models runs/logs results

echo "============================================================"
echo " Full Experiment Grid | ${TOTAL} runs | jobs=${JOBS} | resume=${RESUME}"
echo " Train=${DO_TRAIN} | Eval=${DO_EVAL} | Zip=${DO_ZIP} (${ZIP_OUT})"
echo "============================================================"

START_ALL="$(date +%s)"

# Track active worker PIDs for clean Ctrl-C shutdown
ACTIVE_PIDS=()
ACTIVE_IDS=()
ACTIVE_STARTS=()

cleanup() {
    if [[ "${#ACTIVE_PIDS[@]}" -gt 0 ]]; then
        echo ""
        echo "Interrupted: terminating ${#ACTIVE_PIDS[@]} active worker(s)..." >&2
        kill "${ACTIVE_PIDS[@]}" 2>/dev/null || true
        wait "${ACTIVE_PIDS[@]}" 2>/dev/null || true
    fi
    exit 130
}
trap cleanup INT TERM

# ---------------------------------------------------------------- Phase 1: Train
if [[ "$DO_TRAIN" == "1" ]]; then
    echo ""
    echo ">>> Phase 1: Training (${TOTAL} runs, up to ${JOBS} parallel workers)"

    FAILED_RUNS=()
    COMPLETED=0
    SKIPPED=0

    reap_finished() {
        local new_pids=()
        local new_ids=()
        local new_starts=()
        local i pid rid t0 t1
        for i in "${!ACTIVE_PIDS[@]}"; do
            pid="${ACTIVE_PIDS[$i]}"
            rid="${ACTIVE_IDS[$i]}"
            t0="${ACTIVE_STARTS[$i]}"
            if kill -0 "$pid" 2>/dev/null; then
                new_pids+=("$pid")
                new_ids+=("$rid")
                new_starts+=("$t0")
            else
                t1="$(date +%s)"
                if wait "$pid"; then
                    COMPLETED=$((COMPLETED + 1))
                    echo "  [DONE  ${COMPLETED}/${TOTAL}] ${rid} ($((t1 - t0))s)"
                else
                    COMPLETED=$((COMPLETED + 1))
                    FAILED_RUNS+=("$rid")
                    echo "  [FAIL  ${COMPLETED}/${TOTAL}] ${rid} — see runs/logs/${rid}/train_stdout.log" >&2
                fi
            fi
        done
        ACTIVE_PIDS=("${new_pids[@]}")
        ACTIVE_IDS=("${new_ids[@]}")
        ACTIVE_STARTS=("${new_starts[@]}")
    }

    for i in "${!RUN_IDS[@]}"; do
        run_id="${RUN_IDS[$i]}"
        cfg="${CONFIGS[$i]}"
        best_zip="runs/models/${run_id}.zip"
        final_zip="runs/models/${run_id}_final.zip"

        if [[ "$RESUME" == "1" && -s "$best_zip" && -s "$final_zip" ]]; then
            COMPLETED=$((COMPLETED + 1))
            SKIPPED=$((SKIPPED + 1))
            echo "  [SKIP  ${COMPLETED}/${TOTAL}] ${run_id} (checkpoints already exist)"
            continue
        fi

        while [[ "${#ACTIVE_PIDS[@]}" -ge "$JOBS" ]]; do
            sleep 1
            reap_finished
        done

        mkdir -p "runs/logs/${run_id}"
        stdout_log="runs/logs/${run_id}/train_stdout.log"
        echo "  [START] ${run_id} (log: ${stdout_log})"
        "$PYTHON" src/train.py --config "$cfg" > "$stdout_log" 2>&1 &
        ACTIVE_PIDS+=("$!")
        ACTIVE_IDS+=("$run_id")
        ACTIVE_STARTS+=("$(date +%s)")
    done

    # Wait for all remaining workers
    while [[ "${#ACTIVE_PIDS[@]}" -gt 0 ]]; do
        sleep 1
        reap_finished
    done

    if [[ "${#FAILED_RUNS[@]}" -gt 0 ]]; then
        echo "" >&2
        echo "ERROR: ${#FAILED_RUNS[@]} training run(s) failed: ${FAILED_RUNS[*]}" >&2
        exit 1
    fi

    # Verify Stage 7 artifacts (27 best + 27 final + 27 logs)
    MISSING=0
    for run_id in "${RUN_IDS[@]}"; do
        for f in "runs/models/${run_id}.zip" "runs/models/${run_id}_final.zip" "runs/logs/${run_id}/training_log.csv"; do
            if [[ ! -s "$f" ]]; then
                echo "ERROR: Missing expected training artifact: $f" >&2
                MISSING=$((MISSING + 1))
            fi
        done
    done
    if [[ "$MISSING" -gt 0 ]]; then
        echo "ERROR: $MISSING expected artifact(s) missing after training." >&2
        exit 1
    fi
    echo ">>> Phase 1 complete: all ${TOTAL} best checkpoints, final checkpoints, and logs verified (skipped=${SKIPPED})."
fi

# ---------------------------------------------------------------- Phase 2: Evaluate (sequential)
if [[ "$DO_EVAL" == "1" ]]; then
    echo ""
    echo ">>> Phase 2: Sequential Evaluation (${TOTAL} models on 100 test mazes each)"

    if [[ ! -f "src/evaluate.py" ]]; then
        echo "ERROR: src/evaluate.py not found. Implement src/evaluate.py or re-run with --train-only." >&2
        exit 1
    fi

    for i in "${!RUN_IDS[@]}"; do
        run_id="${RUN_IDS[$i]}"
        cfg="${CONFIGS[$i]}"
        best_zip="runs/models/${run_id}.zip"

        if [[ ! -s "$best_zip" ]]; then
            echo "ERROR: Missing checkpoint for evaluation: $best_zip" >&2
            exit 1
        fi

        echo "  [EVAL $((i + 1))/${TOTAL}] ${run_id} ..."
        "$PYTHON" src/evaluate.py --config "$cfg"
    done

    # Verify Stage 8 CSV row counts
    if [[ -s "results/summary.csv" ]]; then
        summary_rows="$(($(wc -l < results/summary.csv | tr -d ' ') - 1))"
        echo "  results/summary.csv  : ${summary_rows} data rows (expected ${TOTAL})"
    fi
    if [[ -s "results/episodes.csv" ]]; then
        episode_rows="$(($(wc -l < results/episodes.csv | tr -d ' ') - 1))"
        echo "  results/episodes.csv : ${episode_rows} data rows (expected $((TOTAL * 100)))"
    fi
    echo ">>> Phase 2 complete."
fi

# ---------------------------------------------------------------- Phase 3: Export .zip
if [[ "$DO_ZIP" == "1" ]]; then
    echo ""
    echo ">>> Phase 3: Packaging runs/ and results/ into ${ZIP_OUT}"
    "$PYTHON" - "$ZIP_OUT" <<'PY'
import sys, zipfile
from pathlib import Path

zip_path = Path(sys.argv[1])
if zip_path.parent != Path("."):
    zip_path.parent.mkdir(parents=True, exist_ok=True)

include_roots = [Path("runs/models"), Path("runs/logs"), Path("results")]
count = 0
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for root in include_roots:
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=p.as_posix())
                count += 1

size_mb = zip_path.stat().st_size / (1024 * 1024)
print(f"  Packed {count} files -> {zip_path} ({size_mb:.2f} MB)")
PY
fi

END_ALL="$(date +%s)"
ELAPSED=$((END_ALL - START_ALL))
printf "\n============================================================\n"
printf " GRID PIPELINE FINISHED in %dh %dm %ds\n" $((ELAPSED/3600)) $(((ELAPSED%3600)/60)) $((ELAPSED%60))
printf "============================================================\n"