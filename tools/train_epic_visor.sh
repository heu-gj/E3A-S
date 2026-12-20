#!/usr/bin/env bash
# Run from any directory. Extra Hydra overrides or --checkpoint follow the defaults.
set -euo pipefail
cd "$(dirname "$0")/.."
export EPIC_RGB_ROOT="${EPIC_RGB_ROOT:-/data2/gaojia/datasets/EPIC-KITCHENS}"
export EPIC_ANNOTATIONS="${EPIC_ANNOTATIONS:-/data2/gaojia/code/epic-kitchen/epic-kitchens-100-annotations}"
export VISOR_ROOT="${VISOR_ROOT:-/data2/gaojia/datasets/EPIC-VISOR/VISOR}"
extra=("$VISOR_ROOT/frame_mapping.json")
if [[ "${E3A_EXPERIMENT:-}" == epic_v31 || "${E3A_EXPERIMENT:-}" == epic_v3 || "${E3A_EXPERIMENT:-}" == epic_v22 || "${E3A_EXPERIMENT:-}" == epic_v21 || "${E3A_EXPERIMENT:-}" == epic_v2 || "${E3A_EXPERIMENT:-}" == epic_three || "${E3A_EXPERIMENT:-}" == epic_quality || "${E3A_EXPERIMENT:-}" == epic_focus ]]; then
    extra=("$EPIC_ANNOTATIONS/EPIC_100_test_timestamps.csv" "$VISOR_ROOT/GroundTruth-SparseAnnotations/"{annotations,rgb_frames}/val)
fi
for item in "$EPIC_RGB_ROOT" "$EPIC_ANNOTATIONS"/EPIC_100_{train,validation,video_info}.csv \
    "${extra[@]}" "$VISOR_ROOT/GroundTruth-SparseAnnotations/"{annotations,rgb_frames}/train; do
    if [[ ! -e "$item" ]]; then
        echo "Missing EPIC/VISOR input: $item" >&2
        exit 1
    fi
done
resume=0
for arg in "$@"; do
    if [[ "$arg" == --checkpoint || "$arg" == --checkpoint=* ]]; then
        resume=1
    fi
done
if [[ "$resume" == 0 && ! -f "${VGGT_OMEGA_CHECKPOINT:-}" ]] &&
    [[ ( "${E3A_EXPERIMENT:-}" != epic_quality && "${E3A_EXPERIMENT:-}" != epic_focus && "${E3A_EXPERIMENT:-}" != epic_v21 && "${E3A_EXPERIMENT:-}" != epic_v22 && "${E3A_EXPERIMENT:-}" != epic_v3 && "${E3A_EXPERIMENT:-}" != epic_v31 ) || ! -s "${E3A_INIT:-}" ]]; then
    echo "Set VGGT_OMEGA_CHECKPOINT to a pretrained VGGT-Omega .pt file." >&2
    exit 1
fi
exec python -m torch.distributed.run --standalone --nproc-per-node="${NPROC_PER_NODE:-2}" \
    tools/run.py train "experiment=${E3A_EXPERIMENT:-epic_unified_visor}" "$@"
