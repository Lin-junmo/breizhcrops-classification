#!/usr/bin/env python3
"""下载官方 BreizhCrops 2017 L2A H5 和索引文件（可重复执行）。

规则：

* 只写入项目 data 根目录，官方仓库保持只读；
* 已存在文件会保留；只有大小与官方大小一致时才跳过；
* 大小不一致时停止，而不是覆盖文件；
* 只下载预编译 H5 和索引 CSV，不下载原始 CSV 压缩包；
* 大文件不自动重试，网络、权限或磁盘失败会立即停止；
* 默认直连 HTTP；如代理可用，可加 ``--use-env-proxy``；
* 下载先写临时 ``.part`` 文件，校验后原子改名；H5 压缩包先在临时目录解压，
  再移动到目标位置。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import logging
import os
import shutil
import sys
import tarfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO = PROJECT_ROOT / "BreizhCrops"
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "breizhcrops_dataset"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "audit"
REGIONS = ["frh01", "frh02", "frh03", "frh04"]
CHUNK = 1024 * 1024

sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import human_bytes  # noqa: E402


def load_urls(repo: Path) -> Any:
    path = repo / "breizhcrops" / "datasets" / "urls.py"
    spec = importlib.util.spec_from_file_location("_bzh_download_urls", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def opener(use_env_proxy: bool) -> urllib.request.OpenerDirector:
    if use_env_proxy:
        return urllib.request.build_opener()
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def head(url: str, op: urllib.request.OpenerDirector, timeout: int) -> Tuple[int, Optional[int]]:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "breizhcrops-audit/1.0"})
    with op.open(req, timeout=timeout) as response:
        length = response.headers.get("Content-Length")
        return int(response.status), int(length) if length is not None else None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(8 * 1024 * 1024)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def download_to_part(
    url: str,
    part: Path,
    op: urllib.request.OpenerDirector,
    timeout: int,
    expected_size: Optional[int],
) -> int:
    """将单个 URL 下载到 ``part``，不自动重试，返回写入字节数。"""
    if part.exists():
        logging.warning("removing stale partial file %s", part)
        part.unlink()
    part.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "breizhcrops-audit/1.0"})
    written = 0
    started = time.time()
    last_report = 0
    with op.open(req, timeout=timeout) as response, part.open("wb") as f:
        total = response.headers.get("Content-Length")
        total = int(total) if total is not None else expected_size
        while True:
            block = response.read(CHUNK)
            if not block:
                break
            f.write(block)
            written += len(block)
            if written - last_report >= 100 * 1024 * 1024:
                elapsed = max(time.time() - started, 1e-6)
                logging.info("  ... %.1f / %s MiB (%.1f MiB/s)", written / 2**20,
                             human_bytes(total), written / 2**20 / elapsed)
                last_report = written
    if expected_size is not None and written != expected_size:
        raise RuntimeError(f"size mismatch after download: got {written}, expected {expected_size}")
    return written


def extract_single_h5(tar_path: Path, target: Path) -> None:
    """只解压一个普通 .h5 成员，并避免路径穿越。"""
    members = []
    with tarfile.open(tar_path, "r:gz") as tar:
        for member in tar.getmembers():
            if member.isfile() and member.name.endswith(".h5"):
                members.append(member)
        if len(members) != 1:
            raise RuntimeError(f"expected exactly one .h5 in {tar_path}, found {len(members)}")
        member = members[0]
        source = tar.extractfile(member)
        if source is None:
            raise RuntimeError(f"cannot read {member.name} from {tar_path}")
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_target = target.with_suffix(target.suffix + ".part")
        with source, tmp_target.open("wb") as f:
            shutil.copyfileobj(source, f, length=8 * 1024 * 1024)
        os.replace(tmp_target, target)


def manifest_row(
    region: str,
    kind: str,
    url: str,
    expected_size: Optional[int],
    path: Optional[Path],
    status: str,
    sha256: Optional[str] = None,
) -> Dict[str, Any]:
    actual = path.stat().st_size if path and path.exists() else None
    mtime = None
    if path and path.exists():
        mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat()
    return {
        "region": region,
        "kind": kind,
        "url": url,
        "expected_size": expected_size,
        "actual_size": actual,
        "status": status,
        "sha256": sha256 or "",
        "path": str(path) if path else "",
        "mtime_utc": mtime or "",
    }


def parse_regions(value: str) -> list:
    regions = [x.strip().lower() for x in value.split(",") if x.strip()]
    bad = [x for x in regions if x not in REGIONS]
    if bad:
        raise ValueError(f"invalid regions: {bad}; allowed: {REGIONS}")
    return regions



def main() -> int:
    parser = argparse.ArgumentParser(description="Download missing BreizhCrops 2017 L2A H5/index files.")
    parser.add_argument("--repo", default=str(DEFAULT_REPO))
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--regions", default=",".join(REGIONS))
    parser.add_argument("--year", type=int, default=2017)
    parser.add_argument("--level", default="L2A", choices=["L1C", "L2A"])
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--use-env-proxy", action="store_true",
                        help="use HTTP_PROXY/HTTPS_PROXY instead of direct connection")
    parser.add_argument("--dry-run", action="store_true", help="only check files/network; download nothing")
    parser.add_argument("--skip-hash", action="store_true", help="do not compute SHA256 (faster)")
    args = parser.parse_args()

    repo = Path(args.repo).expanduser().resolve()
    data_root = Path(args.data_root).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    regions = parse_regions(args.regions)
    level_dir = data_root / str(args.year) / args.level
    level_dir.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)

    log_path = output / "download_log.txt"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(log_path, mode="a", encoding="utf-8"), logging.StreamHandler(sys.stdout)],
    )
    logging.info("=" * 78)
    logging.info("BreizhCrops %s %s download", args.year, args.level)
    logging.info("repo=%s", repo)
    logging.info("data_root=%s", data_root)
    logging.info("regions=%s", regions)
    logging.info("proxy env: HTTP_PROXY=%s HTTPS_PROXY=%s", os.environ.get("HTTP_PROXY"),
                 os.environ.get("HTTPS_PROXY"))
    logging.info("network mode: %s", "env proxy" if args.use_env_proxy else "direct (ProxyHandler({}))")

    try:
        urls = load_urls(repo)
    except Exception as exc:
        logging.error("cannot load official urls.py: %s: %s", type(exc).__name__, exc)
        return 1

    op = opener(args.use_env_proxy)
    manifest = []

    # 1）联网前先检查磁盘空间。
    usage = shutil.disk_usage(data_root)
    missing_h5 = []
    for region in regions:
        h5_path = level_dir / f"{region}.h5"
        expected = urls.FILESIZES[args.year][args.level][region]
        if h5_path.exists() and h5_path.stat().st_size == expected:
            logging.info("[H5 exists] %s (%s)", h5_path, human_bytes(expected))
        elif h5_path.exists():
            logging.error("[H5 size mismatch] %s exists with %s, expected %s; refusing to overwrite",
                          h5_path, human_bytes(h5_path.stat().st_size), human_bytes(expected))
            return 1
        else:
            missing_h5.append(region)
    peak_need = sum(urls.FILESIZES[args.year][args.level][r] for r in missing_h5) + 1024**3
    logging.info("disk available=%s, conservative free-space requirement=%s",
                 human_bytes(usage.free), human_bytes(peak_need))
    if usage.free < peak_need:
        logging.error("not enough disk space; stop before downloading")
        return 1

    # 2）下载前先用 HEAD 检查所有目标 URL。
    targets = {}
    for region in regions:
        h5_url = urls.H5_URLs[args.year][args.level][region]
        idx_url = urls.INDEX_FILE_URLs[args.year][args.level][region]
        try:
            h5_status, h5_len = head(h5_url, op, args.timeout)
            idx_status, idx_len = head(idx_url, op, args.timeout)
        except Exception as exc:
            logging.error("HEAD failed for %s: %s: %s", region, type(exc).__name__, exc)
            return 1
        logging.info("[HEAD] %s h5=%s %s (%s), index=%s %s (%s)", region, h5_status,
                     human_bytes(h5_len), h5_url, idx_status, human_bytes(idx_len), idx_url)
        if h5_status >= 400 or idx_status >= 400:
            logging.error("HEAD returned an error for %s; stop", region)
            return 1
        targets[region] = (h5_url, h5_len, idx_url, idx_len)

    if args.dry_run:
        logging.info("dry-run: no file downloaded")
        return 0



    # 3）先下载共享元数据。
    shared = [
        ("classmapping", urls.CLASSMAPPINGURL, data_root / "classmapping.csv"),
        ("codes", urls.CODESURL, data_root / "codes.csv"),
    ]
    for kind, url, final in shared:
        if final.exists() and final.stat().st_size > 0:
            logging.info("[%s exists] %s (%s)", kind, final, human_bytes(final.stat().st_size))
            manifest.append(manifest_row("shared", kind, url, None, final, "exists"))
            continue
        try:
            status, length = head(url, op, args.timeout)
            part = final.with_suffix(final.suffix + ".part")
            logging.info("[download] %s -> %s", url, final)
            download_to_part(url, part, op, args.timeout, length)
            os.replace(part, final)
            manifest.append(manifest_row("shared", kind, url, length, final, "downloaded"))
        except Exception as exc:
            logging.error("failed to download %s: %s: %s", url, type(exc).__name__, exc)
            return 1

    # 4）逐区域下载索引 CSV，再下载 H5。
    manifest_path = output / "download_manifest.csv"
    fieldnames = ["region", "kind", "url", "expected_size", "actual_size",
                  "status", "sha256", "path", "mtime_utc"]
    with manifest_path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for row in manifest:
            writer.writerow(row)

        for region in regions:
            h5_url, h5_len, idx_url, idx_len = targets[region]
            h5_path = level_dir / f"{region}.h5"
            idx_path = level_dir / f"{region}.csv"

            if idx_path.exists() and idx_len is not None and idx_path.stat().st_size == idx_len:
                logging.info("[index exists] %s (%s)", idx_path, human_bytes(idx_len))
                row = manifest_row(region, "index", idx_url, idx_len, idx_path, "exists",
                                   None if args.skip_hash else sha256_file(idx_path))
            elif idx_path.exists():
                logging.error("[index size mismatch] %s exists with %s, expected %s; refusing to overwrite",
                              idx_path, human_bytes(idx_path.stat().st_size), human_bytes(idx_len))
                return 1
            else:
                try:
                    part = idx_path.with_suffix(idx_path.suffix + ".part")
                    logging.info("[download] %s -> %s", idx_url, idx_path)
                    download_to_part(idx_url, part, op, args.timeout, idx_len)
                    os.replace(part, idx_path)
                    row = manifest_row(region, "index", idx_url, idx_len, idx_path, "downloaded",
                                       None if args.skip_hash else sha256_file(idx_path))
                except Exception as exc:
                    logging.error("failed to download index for %s: %s: %s", region, type(exc).__name__, exc)
                    return 1
            writer.writerow(row)
            manifest.append(row)
            csvfile.flush()


            expected_h5 = urls.FILESIZES[args.year][args.level][region]
            if h5_path.exists() and h5_path.stat().st_size == expected_h5:
                logging.info("[H5 exists] %s (%s)", h5_path, human_bytes(expected_h5))
                row = manifest_row(region, "h5", h5_url, expected_h5, h5_path, "exists",
                                   None if args.skip_hash else sha256_file(h5_path))
            elif h5_path.exists():
                logging.error("[H5 size mismatch] %s exists with %s, expected %s; refusing to overwrite",
                              h5_path, human_bytes(h5_path.stat().st_size), human_bytes(expected_h5))
                return 1
            else:
                tar_path = level_dir / f"{region}.h5.tar.gz"
                part_tar = tar_path.with_suffix(tar_path.suffix + ".part")
                try:
                    logging.info("[download] %s -> %s", h5_url, tar_path)
                    download_to_part(h5_url, part_tar, op, args.timeout, h5_len)
                    os.replace(part_tar, tar_path)
                    logging.info("[extract] %s -> %s", tar_path, h5_path)
                    extract_single_h5(tar_path, h5_path)
                    if h5_path.stat().st_size != expected_h5:
                        raise RuntimeError(
                            f"H5 size mismatch after extract: {h5_path.stat().st_size}, expected {expected_h5}")
                    tar_path.unlink()
                    row = manifest_row(region, "h5", h5_url, expected_h5, h5_path, "downloaded",
                                       None if args.skip_hash else sha256_file(h5_path))
                except Exception as exc:
                    logging.error("failed to download/extract H5 for %s: %s: %s", region, type(exc).__name__, exc)
                    for p in (part_tar, tar_path):
                        if p.exists():
                            logging.error("leaving partial file for inspection: %s", p)
                    return 1
            writer.writerow(row)
            manifest.append(row)
            csvfile.flush()

    logging.info("manifest written to %s", manifest_path)
    logging.info("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

