#!/usr/bin/env bash
# Keep the quality baseline and its optimizer state in a separate directory.
set -euo pipefail
cd "$(dirname "$0")/.."
export E3A_EXPERIMENT=epic_focus
export E3A_BATCH="${E3A_BATCH:-4}"
export E3A_OUTPUT="${E3A_OUTPUT:-outputs/epic_focus_bs$E3A_BATCH}"
export E3A_QUICK_EVERY="${E3A_QUICK_EVERY:-500}"
export E3A_QUICK_BATCHES="${E3A_QUICK_BATCHES:-8}"
if [[ -n "${E3A_INIT:-}" && ! -s "$E3A_INIT" && ! -s "$E3A_OUTPUT/last.pt" ]]; then
    echo "Missing $E3A_INIT" >&2
    exit 1
fi
exec bash tools/train_joint.sh "$@"
