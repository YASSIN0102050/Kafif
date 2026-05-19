#!/usr/bin/env bash
# OpenVINO post-training quantization helper for Raspberry Pi / low-TDP laptops.
# Prereqs: openvino-dev, ONNX export of your Smart Basira auxiliary model.
#
# Usage:
#   bash scripts/quantize_openvino.sh /path/to/model.onnx /path/to/output_ir_dir
#
# Asymptotic cost dominated by calibration dataset size N: O(N * forward).

set -euo pipefail
ONNX="${1:?onnx path}"
OUT="${2:?output dir}"
python -m openvino.tools.mo --input_model "${ONNX}" --output_dir "${OUT}"
