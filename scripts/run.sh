#!/bin/bash
# Hardening job (this iteration): reference + comparisons + variants + shortcuts + scoring.
set -uo pipefail
cd "$(dirname "$0")/.."
bash redteam/hardening/run_job.sh
