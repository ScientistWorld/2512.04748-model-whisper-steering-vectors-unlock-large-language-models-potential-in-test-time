#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."

# Assumes scripts/download.sh has already populated data/downloads/ on a
# networked node. Compute nodes are offline, so this script only runs local
# artifacts and evaluation.
scripts/run.sh
