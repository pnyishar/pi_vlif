"""Download exactly the files in the approved plan: ``python -m sim.profiles.download data_33bus``."""
from __future__ import annotations

import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sim.config import REPO_ROOT, load_config

PLAN = REPO_ROOT / "data" / "interim" / "profiles" / "download_plan.json"
RAW_DIR = REPO_ROOT / "data" / "raw" / "smartds"


def local_path(key: str) -> Path:
    return RAW_DIR / key.rsplit("/", 1)[1]


def fetch(url: str, target: Path, size: int, timeout: float) -> bool:
    """Download one file unless a complete copy exists. Returns True if downloaded."""
    if target.is_file() and target.stat().st_size == size:
        return False
    part = target.with_name(target.name + ".part")
    with urllib.request.urlopen(url, timeout=timeout) as response, part.open("wb") as fh:
        while chunk := response.read(1 << 18):
            fh.write(chunk)
    if part.stat().st_size != size:
        raise OSError(f"{target.name}: got {part.stat().st_size} bytes, expected {size}")
    part.replace(target)
    return True


def main() -> int:
    src = load_config(sys.argv[1]).require("profiles.source")
    plan = json.loads(PLAN.read_text())
    files = {k: s for group in plan["files"].values() for k, s in group.items()}
    if sum(files.values()) > src["max_download_bytes"]:
        raise RuntimeError("the plan is larger than profiles.source.max_download_bytes")
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    def job(item):
        key, size = item
        return fetch(f"{plan['bucket_url']}/{key}", local_path(key), size, src["timeout_seconds"])

    with ThreadPoolExecutor(src["parallel_downloads"]) as pool:
        new = sum(pool.map(job, files.items()))
    print(f"{len(files)} files present and size-checked, {new} downloaded now")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
