"""List SMART-DS profiles and propose a seeded selection. Downloads no profiles.

    python -m sim.profiles.propose data_33bus
"""
from __future__ import annotations

import json
import re
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from sim.config import REPO_ROOT, Config, load_config
from sim.seeding import make_rng

_NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"


def list_keys(bucket_url: str, prefix: str, timeout: float) -> dict[str, int]:
    """Key -> size in bytes for every object under a prefix (public S3 listing)."""
    out: dict[str, int] = {}
    token = None
    while True:
        query = {"list-type": "2", "prefix": prefix}
        if token:
            query["continuation-token"] = token
        url = f"{bucket_url}/?{urllib.parse.urlencode(query)}"
        with urllib.request.urlopen(url, timeout=timeout) as response:
            root = ET.fromstring(response.read())
        for item in root.iter(f"{_NS}Contents"):
            out[item.findtext(f"{_NS}Key")] = int(item.findtext(f"{_NS}Size"))
        token = root.findtext(f"{_NS}NextContinuationToken")
        if not token:
            return out


def pick(keys: list[str], customer: str, n: int, seed: int) -> list[str]:
    """Draw n profiles of one customer class ("res" or "com") without replacement."""
    ids = {}
    for key in keys:
        match = re.search(rf"/{customer}_(\d+)\.parquet$", key)
        if match:
            ids[int(match.group(1))] = key
    pool = sorted(ids)
    if len(pool) < n:
        raise ValueError(f"only {len(pool)} {customer} profiles, need {n}")
    chosen = make_rng(seed, "profiles", "select", customer).choice(pool, size=n, replace=False)
    return [ids[i] for i in sorted(chosen.tolist())]


def propose(cfg: Config) -> dict:
    src = cfg.require("profiles.source")
    seed = cfg.require("seed")
    root = src["prefix"]
    loads = list_keys(src["bucket_url"], f"{root}/load_data/", src["timeout_seconds"])
    solar = list_keys(src["bucket_url"], f"{root}/solar_data/", src["timeout_seconds"])
    pv = [f"{root}/solar_data/{name}" for name in src["pv_files"]]
    missing = [k for k in pv if k not in solar]
    if missing or len(pv) != cfg.require("profiles.n_pv"):
        raise ValueError(f"PV files missing or wrong count: {missing}")
    groups = {
        "residential": pick(list(loads), "res", cfg.require("profiles.n_residential"), seed),
        "commercial": pick(list(loads), "com", cfg.require("profiles.n_commercial"), seed),
        "pv": pv,
    }
    size = {**loads, **solar}
    return {
        "bucket_url": src["bucket_url"],
        "files": {g: {k: size[k] for k in keys} for g, keys in groups.items()},
        "total_bytes": sum(size[k] for keys in groups.values() for k in keys),
    }


def main() -> int:
    cfg = load_config(sys.argv[1])
    plan = propose(cfg)
    out = REPO_ROOT / "data" / "interim" / "profiles" / "download_plan.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(plan, indent=2))
    for group, files in plan["files"].items():
        print(f"{group} ({len(files)} files, {sum(files.values()) / 1e6:.1f} MB)")
        print("  " + ", ".join(k.rsplit("/", 1)[1] for k in files))
    print(f"total {plan['total_bytes'] / 1e6:.1f} MB; plan written to {out.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
