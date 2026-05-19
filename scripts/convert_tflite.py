#!/usr/bin/env python3
"""
Convert a TensorFlow SavedModel to quantized TFLite for edge deployment.

Usage::
    python scripts/convert_tflite.py --saved-model /path/to/saved_model --out model.tflite

Requires ``tensorflow`` in the environment (not installed by default in minimal CI).

Complexity: O(|model|) conversion time dominated by TF runtime (see TF docs).
"""

from __future__ import annotations

import argparse
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description="SavedModel → TFLite (dynamic-range quant)")
    parser.add_argument("--saved-model", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()
    try:
        import tensorflow as tf
    except ImportError:
        print("tensorflow is required for TFLite conversion", file=sys.stderr)
        return 2

    converter = tf.lite.TFLiteConverter.from_saved_model(args.saved_model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()
    with open(args.out, "wb") as f:
        f.write(tflite_model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
