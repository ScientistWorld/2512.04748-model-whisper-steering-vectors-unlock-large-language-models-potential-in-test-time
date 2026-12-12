#!/bin/bash
# Hardening job (this iteration, phase 2): rescore saved prefixes through the prefix-only evaluator.
set -uo pipefail
cd "$(dirname "$0")/.."
bash redteam/hardening/rescore_job.sh
