#!/usr/bin/env bash
# Optional: download real low-resource QA subsets for extension experiments.
# The built-in benchmark (low_resource_benchmark.json) already runs offline.
set -euo pipefail
mkdir -p data/raw
echo "Downloading TyDiQA-GoldP (Swahili, Bengali, Telugu) and MLQA subsets..."
# TyDiQA-GoldP official release
curl -L -o data/raw/tydiqa-goldp-v1.1-dev.tar.gz \
  https://storage.googleapis.com/tydiqa/v1.1/tydiqa-goldp-v1.1-dev.tar.gz || true
curl -L -o data/raw/tydiqa-goldp-v1.1-train.tar.gz \
  https://storage.googleapis.com/tydiqa/v1.1/tydiqa-goldp-v1.1-train.tar.gz || true
echo "Done. Convert the JSON/TSV passages into data/low_resource_benchmark.json format to evaluate on real data."
