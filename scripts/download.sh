#!/bin/bash
# Estimated downloads: Qwen2.5-Math-1.5B model ~3.2 GB plus small math data files <5 MB.
# Disk usage after extraction/cache: ~3.5 GB in data/downloads/.

set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p data/downloads/models data/downloads/math_benchmarks

MODEL_DIR=data/downloads/models/Qwen2.5-Math-1.5B
mkdir -p "$MODEL_DIR"
for file in \
  .gitattributes LICENSE README.md config.json generation_config.json \
  merges.txt tokenizer.json tokenizer_config.json vocab.json model.safetensors
do
  if [ ! -s "$MODEL_DIR/$file" ]; then
    curl -fL -C - "https://huggingface.co/Qwen/Qwen2.5-Math-1.5B/resolve/main/$file" \
      -o "$MODEL_DIR/$file"
  fi
done

[ -s data/downloads/math_benchmarks/math500_test.jsonl ] || \
  curl -fL https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl \
    -o data/downloads/math_benchmarks/math500_test.jsonl

[ -s data/downloads/math_benchmarks/amc23_test.jsonl ] || \
  curl -fL https://raw.githubusercontent.com/kkkkxy/TTSV/main/Qwen2.5-Eval/evaluation/data/amc23/test.jsonl \
    -o data/downloads/math_benchmarks/amc23_test.jsonl
