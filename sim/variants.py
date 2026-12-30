"""Build dataset variants (Step 9) from the base results of a feeder.

    python -m sim.variants data_33bus:noise_x2 [data_33bus:noise_x3 ...]

Copies the base results of the steps before ``first_step`` and runs the rest of the pipeline
with the variant's config. The base folders are only read.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import time

from sim.config import REPO_ROOT, Config, interim_dir, load_config, processed_dir

PIPELINE = (  # (step, module)
    (3, "sim.profiles.process"),
    (4, "sim.powerflow.run"),
    (5, "sim.measurement.build"),
    (6, "sim.estimation.check"),
    (6, "sim.estimation.parallel"),
    (7, "attacks.check"),
    (8, "sim.estimation.missing"),  # only for variants with missing readings
    (8, "sim.assemble.build"),
)
RESULTS = {  # files of each step that later steps read
    3: ("load_p.parquet", "load_q.parquet", "pv_p.parquet", "assignment.json", "step3_checks.json"),
    4: ("truth/state.parquet", "truth/measurements.parquet", "truth/status.parquet", "step4_checks.json"),
    5: ("measurements/z.parquet", "measurements/missing.parquet", "measurements/sensors.json", "truth/noise.parquet",
        "step5_checks.json"),
    6: ("estimation/clean_test.parquet", "estimation/clean_test_states.parquet", "step6_checks.json"),
    7: ("step7_checks.json",),
}


def prepare(cfg: Config) -> None:
    """Fresh interim folder with copies (not links, so nothing can write through to the base)."""
    first = cfg.require("variant.first_step")
    if not 3 <= first <= 8:
        raise ValueError(f"cannot start a variant at step {first}")
    source, target = interim_dir(cfg, base=True), interim_dir(cfg)
    if target.exists():
        shutil.rmtree(target)  # written only by this program, under data/interim/variants
    for step, files in RESULTS.items():
        for name in files if step < first else ():
            (target / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / name, target / name)
    target.mkdir(parents=True, exist_ok=True)


def build(name: str) -> int:
    cfg = load_config(name)
    if (processed_dir(cfg) / "meta.json").is_file():
        print(f"{name}: already built, delete its folder to build it again")
        return 0
    prepare(cfg)
    log = interim_dir(cfg) / "log.txt"
    for step, module in PIPELINE:
        if step < cfg.require("variant.first_step"):
            continue
        if module == "sim.estimation.missing" and not cfg.require("measurement.missing_fraction"):
            continue
        start = time.perf_counter()
        with log.open("a") as fh:
            code = subprocess.run([sys.executable, "-m", module, name], cwd=REPO_ROOT, stdout=fh,
                                  stderr=subprocess.STDOUT).returncode
        print(f"{name}: step {step} {module} {'ok' if code == 0 else 'FAILED'} "
              f"({time.perf_counter() - start:.0f} s)", flush=True)
        if code:
            print(f"see {log.relative_to(REPO_ROOT)}")
            return code
    return 0


def main() -> int:
    names = sys.argv[1:]
    for name in names:
        load_config(name).require("variant.name")  # fail before the first long run
    return max((build(n) for n in names), default=0)


if __name__ == "__main__":
    raise SystemExit(main())
