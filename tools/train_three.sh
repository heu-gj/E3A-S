#!/usr/bin/env bash
# New run, isolated from the two-source baseline. Batch size is per GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
export E3A_BATCH="${E3A_BATCH:-4}"
export E3A_OUTPUT="${E3A_OUTPUT:-outputs/epic_three_bs$E3A_BATCH}"
export E3A_EXPERIMENT=epic_three
exec bash tools/train_joint.sh "$@"
