#!/usr/bin/env python3
"""对 custom24 缓存进行只读独立复验。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.custom24 import verify_cache  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify custom24 cache without rebuilding it.")
    parser.add_argument("--cache-dir", default=str(PROJECT_ROOT / "outputs/cache/custom24"))
    parser.add_argument("--data-root", default=str(PROJECT_ROOT / "data/breizhcrops_dataset"))
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    cache_dir = Path(args.cache_dir).expanduser().resolve()
    data_root = Path(args.data_root).expanduser().resolve()
    out = Path(args.output).expanduser().resolve() if args.output else cache_dir / "verification_check.json"
    checks = verify_cache(cache_dir, data_root, n_samples=args.samples, seed=args.seed)
    out.write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: checks[k] for k in (
        "n_rows", "X_shape", "shape_ok", "ids_unique", "index_rows_match",
        "mask_count_consistent", "X_valid_finite", "X_missing_nan",
        "Q_valid_finite", "Q_missing_nan", "recomputed_rows",
        "recompute_mismatches", "all_checks",
    )}, ensure_ascii=False, indent=2))
    return 0 if checks["all_checks"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
