#!/bin/bash
# Prefix from variant_reference_seed17, decoded at 3072 tokens, vs the 3072-token frozen baseline.
R="$(cd "$(dirname "$0")" && pwd)"
bash "$R/../common/eval3072_variant.sh" "$R" "$R/../variant_reference_seed17"
