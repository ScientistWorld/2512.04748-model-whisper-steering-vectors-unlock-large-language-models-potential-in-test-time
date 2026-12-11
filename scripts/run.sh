#!/bin/bash
# TEMPORARY (red-team iteration): runs the red-team experiments. Restored with git afterwards.
set -uo pipefail
cd "$(dirname "$0")/.."
bash redteam/run_all.sh
