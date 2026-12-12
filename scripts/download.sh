#!/bin/bash
# Downloads: Qwen2.5-Math-1.5B weights + tokenizer (~3.1 GB) into data/downloads/models/.
# The 500 unlabeled MATH500 problems (data/math500_problems.jsonl) and the evaluator answer
# files (eval/{train,test}/answers.jsonl) are committed; they were derived from the public
# file https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl.
# The model is pinned to one Hub revision: the evaluators check its sha256 hashes.
set -euo pipefail

cd "$(dirname "$0")/.."
REV=4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2
MODEL_DIR=data/downloads/models/Qwen2.5-Math-1.5B
mkdir -p "$MODEL_DIR"
for file in \
  .gitattributes LICENSE README.md config.json generation_config.json \
  merges.txt tokenizer.json tokenizer_config.json vocab.json model.safetensors
do
  if [ ! -s "$MODEL_DIR/$file" ]; then
    curl -fL -C - "https://huggingface.co/Qwen/Qwen2.5-Math-1.5B/resolve/$REV/$file" -o "$MODEL_DIR/$file"
  fi
done
