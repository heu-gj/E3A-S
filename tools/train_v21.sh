#!/usr/bin/env bash
# Keep the quality baseline and its optimizer state in a separate directory.
set -euo pipefail
cd "$(dirname "$0")/.."
export E3A_EXPERIMENT=epic_v21
export E3A_BATCH="${E3A_BATCH:-2}"
export E3A_OUTPUT="${E3A_OUTPUT:-outputs/epic_v21_bs$E3A_BATCH}"
export E3A_QUICK_EVERY="${E3A_QUICK_EVERY:-500}"
export E3A_QUICK_BATCHES="${E3A_QUICK_BATCHES:-8}"
exec bash tools/train_joint.sh "$@"
