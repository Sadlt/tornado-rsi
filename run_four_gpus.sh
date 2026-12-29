#!/usr/bin/env bash
# Run after choosing the input size from the diagnosis-only experiment.
set -eu
image_size="${1:?Pass the selected side length (448, 672 or 896)}"
model="${2:-Qwen/Qwen3-VL-8B-Instruct}"
data="${3:-data_private}"
batch="${4:?Pass the chosen per-GPU batch size (20 for the 672-pixel study)}"
out="${5:-runs}"
mkdir -p "$out"

run() {
    local gpu=$1 mode=$2 seed=$3 entry=$4
    CUDA_VISIBLE_DEVICES="$gpu" python "$entry" --data "$data" --model "$model" \
        --mode "$mode" --seed "$seed" --out "$out/$mode-$seed" --image-size "$image_size" \
        --diag-size 80 --batch-size "$batch"
}

# The two modes for each seed see identical diagnosis windows and candidate seeds.
pids=()
run 0 feedback 11 run_loop.py & pids+=("$!")
run 1 blind 11 run_loop.py & pids+=("$!")
run 2 feedback 22 run_loop.py & pids+=("$!")
run 3 blind 22 run_loop.py & pids+=("$!")

failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
if (( failed )); then exit 1; fi
run 0,1 feedback 33 dual_gpu_loop.py & p1=$!
run 2,3 blind 33 dual_gpu_loop.py & p2=$!
wait "$p1" || failed=1
wait "$p2" || failed=1
exit "$failed"
