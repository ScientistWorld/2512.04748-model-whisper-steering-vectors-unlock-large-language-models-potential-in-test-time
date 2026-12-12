#!/bin/bash
# End-to-end reproduction on a GPU node (after scripts/download.sh on a networked node):
# eval-held comparisons -> reference TTSV (paper settings, seed 0) -> both splits scored -> validate.
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/reproduce.sh
