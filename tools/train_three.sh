#!/usr/bin/env bash
# New run, isolated from the two-source baseline. Batch size is per GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
export E3A_BATCH="${E3A_BATCH:-4}"
export E3A_OUTPUT="${E3A_OUTPUT:-outputs/epic_three_bs$E3A_BATCH}"
export E3A_EXPERIMENT=epic_three
# Global validation batches per source, shared across ranks. Set interval 0 to disable.
export E3A_QUICK_EVERY="${E3A_QUICK_EVERY:-500}"
export E3A_QUICK_BATCHES="${E3A_QUICK_BATCHES:-8}"
exec bash tools/train_joint.sh "$@"
