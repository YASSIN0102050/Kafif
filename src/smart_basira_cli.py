"""
Smart Basira CLI entrypoint.

This repo is intentionally privacy-first: all processing is local by default.

End-user mode:
- suppresses debug logs and warnings
- prints only the final user-facing result
"""

from __future__ import annotations

import argparse
import os
import sys

from dotenv import load_dotenv

from smart_basira_user import run_product_mode
from smart_basira_ui import run_ui


def _validate_env() -> bool:
    key = os.getenv("GOOGLE_API_KEY", "")
    if not key or key == "your_google_api_key_here":
        print("⚠️  تحذير: GOOGLE_API_KEY غير محدد — سيعمل في وضع offline")
        print("   أنشئ ملف .env وضع مفتاحك من: https://aistudio.google.com/apikey")
        return False
    return True


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    _validate_env()
    parser = argparse.ArgumentParser(prog="smart-basira", add_help=True)
    parser.add_argument(
        "--product",
        action="store_true",
        help="Run final user mode (quiet; prints only final result).",
    )
    parser.add_argument(
        "--ui",
        action="store_true",
        help="Launch full user-facing chat interface (quiet, continuous).",
    )
    ns = parser.parse_args(argv)

    if ns.product:
        print(run_product_mode(), end="")
        return 0
    if ns.ui:
        run_ui()
        return 0

    parser.print_help(sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

