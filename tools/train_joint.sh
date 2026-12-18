#!/usr/bin/env bash
# Start or continue the two-GPU EPIC/VISOR + EntitySeg experiment.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-2}"
export VGGT_OMEGA_CHECKPOINT="${VGGT_OMEGA_CHECKPOINT:-$PWD/pretrained/vggt_omega_1b_512.pt}"
export ENTITYSEG_ROOT="${ENTITYSEG_ROOT:-/data2/gaojia/datasets/EntitySeg}"
export OPENCV_FFMPEG_READ_ATTEMPTS="${OPENCV_FFMPEG_READ_ATTEMPTS:-65536}"
export E3A_BLOCK_MOMENTS=1 PYTHONUNBUFFERED=1 E3A_EXPERIMENT="${E3A_EXPERIMENT:-epic_entityseg_detail}"
batch="${E3A_BATCH:-2}"
[[ "$batch" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid per-GPU batch size" >&2; exit 1; }
suffix=""
if [[ "$batch" != 2 ]]; then suffix="_bs$batch"; fi
output="${E3A_OUTPUT:-outputs/epic_entityseg_detail_recovery$suffix}"
if [[ -t 1 ]]; then
    export E3A_LIVE=1
    export COLUMNS="$(tput cols 2>/dev/null || echo 100)"
fi
mkdir -p "$output"
exec 9>"$output/.train.lock"
flock -n 9 || { echo "Training already active in $output" >&2; exit 1; }
resume=()
if [[ -s "$output/last.pt" ]]; then
    echo "Resuming $output/last.pt"
    resume=(--checkpoint "$output/last.pt")
fi
bash tools/train_epic_visor.sh "output_dir=$output" \
    "loader.batch_size=$batch" "loader.num_workers=${E3A_WORKERS:-2}" training.epochs=10 \
    training.learning_rate=0.0001 training.weight_decay=0.01 \
    training.freeze_backbone=true training.max_grad_norm=1.0 \
    training.log_every=20 training.save_every=500 training.preview_every=500 data.epic_skip_bad_rgb=true \
    "${resume[@]}" "$@" 2>&1 | tee >(stdbuf -oL tr '\r' '\n' >> "$output/train.log")
