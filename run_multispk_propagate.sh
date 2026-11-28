#!/usr/bin/env bash
# Run sam2_propagate.py for all speakers on the GPUs with the most free memory.
# Picks up to MAX_GPUS GPUs and starts as many worker queues on each as fit,
# assuming each job needs MEM_PER_JOB MiB. Each queue runs its speakers in turn.
# Usage: [GPUS=2,3] [MEM_PER_JOB=4000] [MAX_GPUS=2] [MAX_JOBS_PER_GPU=4] ./run_multispk_propagate.sh SESSION
#   SESSION: data-collection session to propagate (e.g. D1A) — required

set -euo pipefail
cd "$(dirname "$0")"

DATASET="longitudinal"
SESSION="${1:-}"
if [[ -z "$SESSION" ]]; then
    echo "ERROR: SESSION is required (e.g. D1A)." >&2
    echo "Usage: $0 SESSION" >&2
    exit 1
fi

MEM_PER_JOB="${MEM_PER_JOB:-4000}"          # MiB of GPU memory one job needs (measured ~2500)
MAX_GPUS="${MAX_GPUS:-2}"
MAX_JOBS_PER_GPU="${MAX_JOBS_PER_GPU:-4}"
RESERVE=2000                                 # MiB left free on each GPU

ALL_SPEAKERS=(ID01 ID02 ID03 ID07 ID08 ID09 ID10 ID11 ID12 ID13 ID14 ID16 ID17 ID18 ID20 ID21)

# One entry per worker queue: the GPU it runs on.
WORKER_GPU_IDS=()
while IFS=', ' read -r gpu free; do
    n=$(( (free - RESERVE) / MEM_PER_JOB ))
    (( n > MAX_JOBS_PER_GPU )) && n=$MAX_JOBS_PER_GPU
    echo "GPU $gpu: $free MiB free -> $n job(s)"
    for ((j=0; j<n; j++)); do WORKER_GPU_IDS+=("$gpu"); done
done < <(nvidia-smi ${GPUS:+-i "$GPUS"} --query-gpu=index,memory.free --format=csv,noheader,nounits \
         | sort -t, -k2 -nr | head -n "$MAX_GPUS")

NUM_WORKERS=${#WORKER_GPU_IDS[@]}
if (( NUM_WORKERS == 0 )); then
    echo "ERROR: no GPU has $((MEM_PER_JOB + RESERVE)) MiB free." >&2
    exit 1
fi

# Distribute speakers round-robin across worker queues
declare -a GPU_SPEAKERS
for ((g=0; g<NUM_WORKERS; g++)); do GPU_SPEAKERS[$g]=""; done
for ((i=0; i<${#ALL_SPEAKERS[@]}; i++)); do
    g=$((i % NUM_WORKERS))
    GPU_SPEAKERS[$g]="${GPU_SPEAKERS[$g]} ${ALL_SPEAKERS[$i]}"
done

echo "=== Propagation: ${#ALL_SPEAKERS[@]} speakers, session ${SESSION}, ${NUM_WORKERS} worker queues ==="
for ((g=0; g<NUM_WORKERS; g++)); do
    echo "Worker $((g + 1)) on GPU ${WORKER_GPU_IDS[$g]}:${GPU_SPEAKERS[$g]}"
done
echo ""
[[ -n "${DRY_RUN:-}" ]] && exit 0

# Launch worker queues in parallel
PIDS=()
for ((g=0; g<NUM_WORKERS; g++)); do
    gpu_id=${WORKER_GPU_IDS[$g]}
    read -ra spk_list <<< "${GPU_SPEAKERS[$g]}"
    (
        for spk in "${spk_list[@]}"; do
            echo "[GPU ${gpu_id}] Starting $spk ($SESSION) ..."
            python -u sam2_propagate.py \
                --spk "$spk" --dataset "$DATASET" --data-session "$SESSION" \
                --gpus "$gpu_id" --jobs 1 2>&1 | sed -u "s/^/[GPU${gpu_id} $spk] /" \
                || echo "[GPU ${gpu_id}] FAILED $spk"
            echo "[GPU ${gpu_id}] Finished $spk"
        done
    ) &
    PIDS+=($!)
done

echo "Waiting for all ${NUM_WORKERS} worker queues to finish..."
wait "${PIDS[@]}"

echo ""
echo "=== All queues done; check the log for FAILED and 'ERROR on' ==="
