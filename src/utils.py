"""项目通用的小型格式化与 JSON 写出工具。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional


def human_bytes(n: Optional[int]) -> str:
    """将字节数格式化为可读字符串；``None`` 返回 unknown。"""
    if n is None:
        return "unknown"
    n = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024.0 or unit == "TiB":
            return f"{n:.2f} {unit}"
        n /= 1024.0
    return f"{n:.2f} TiB"


def save_json(path: Path, obj: Any) -> None:
    """将对象以 UTF-8 JSON 写入文件。"""
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
