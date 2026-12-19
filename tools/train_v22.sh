#!/usr/bin/env bash
# Fine-tune a full E3A V2.1 checkpoint with fresh grouped optimizer state.
set -euo pipefail
cd "$(dirname "$0")/.."
export E3A_EXPERIMENT=epic_v22
export E3A_BATCH="${E3A_BATCH:-1}"
export E3A_OUTPUT="${E3A_OUTPUT:-outputs/epic_v22_bs$E3A_BATCH}"
export E3A_INIT="${E3A_INIT:-outputs/epic_v21_bs2/last.pt}"
export E3A_CACHE_DIR="${E3A_CACHE_DIR:-/data2/gaojia/datasets/E3A_CACHE}"
export E3A_QUICK_EVERY="${E3A_QUICK_EVERY:-500}"
export E3A_QUICK_BATCHES="${E3A_QUICK_BATCHES:-8}"
if [[ ! -s "$E3A_OUTPUT/last.pt" && ! -s "$E3A_INIT" ]]; then
    echo "Missing E3A checkpoint $E3A_INIT. Set E3A_INIT to your V2.1 last.pt or best.pt." >&2
    exit 1
fi
exec bash tools/train_joint.sh training.freeze_backbone=false training.learning_rate=0.00005 training.epochs=1 training.preview_every=250 "$@"
