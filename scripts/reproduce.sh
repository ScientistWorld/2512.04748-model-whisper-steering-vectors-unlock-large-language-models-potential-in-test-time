#!/bin/bash
set -euo pipefail

cd /home/user
scripts/baseline.sh
scripts/method.sh
scripts/evaluate.sh
