"""Which quantities are metered, their noise level, and the noise itself."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from sim.config import Config
from sim.feeders.base import FeederModel
from sim.measurement.hx import Measurement, measurement_id
from sim.seeding import make_rng


@dataclass(frozen=True)
class Sensor:
    measurement: Measurement
    device: str  # "pmu", "ami", "line_sensor" or "virtual"


def place_sensors(feeder: FeederModel, cfg: Config) -> list[Sensor]:
    """Every phase counts as a separate reading. P and Q are metered at each node with load or PV."""
    c = cfg.require("measurement.placement")
    pv = {i for b in cfg.require("profiles.pv_buses") for i in feeder.nodes_of_bus(b)}
    metered = sorted(set(feeder.load_nodes) | pv)
    load_buses = list(dict.fromkeys(feeder.nodes[i].bus for i in feeder.load_nodes))
    out: list[Sensor] = []

    if c["pmu_at_reference"]:
        out += [Sensor(Measurement(t, i), "pmu") for t in ("pmu_v_mag", "pmu_angle") for i in feeder.source_nodes]

    laterals = c["lateral_head_branches"]
    low, high = c["n_lateral_range"]
    if not low <= len(laterals) <= high:
        raise ValueError(f"{len(laterals)} lateral sensors, expected {low} to {high}")
    for branch in [c["feeder_head_branch"], *laterals]:
        out += [Sensor(Measurement(t, k), "line_sensor") for t in ("p_flow", "q_flow")
                for k in feeder.branch_rows(branch)]

    if c["injection_at_all_loads"]:
        out += [Sensor(Measurement(t, i), "ami") for t in ("p_inj", "q_inj") for i in metered]
    n_v = round(c["voltage_meter_fraction"] * len(load_buses))
    rng = make_rng(cfg.require("seed"), feeder.name, "placement", "voltage_meters")
    chosen = set(rng.choice(load_buses, size=n_v, replace=False).tolist())
    out += [Sensor(Measurement("v_mag", i), "ami") for i in metered if feeder.nodes[i].bus in chosen]

    if c["virtual_zero_injection"]:
        powered = set(metered) | set(feeder.source_nodes)
        empty = [i for i in range(feeder.n_nodes) if i not in powered]
        out += [Sensor(Measurement(t, i), "virtual") for t in ("p_inj", "q_inj") for i in empty]
    return out


def sensor_sigma(sensors: Sequence[Sensor], z_true_reference: np.ndarray, cfg: Config) -> np.ndarray:
    """One constant sigma per sensor, from noise-free values (steps x sensors) of a reference period."""
    noise = cfg.require("measurement.noise")
    scale = noise.get("scale", 1.0)  # noise-level variants
    typical = np.abs(z_true_reference).mean(axis=0)
    sigma = np.empty(len(sensors))
    for k, s in enumerate(sensors):
        if s.device == "virtual":
            sigma[k] = noise["virtual_sigma_pu"]
        elif s.measurement.type == "pmu_angle":
            sigma[k] = noise["pmu_angle_rad"]
        else:
            sigma[k] = max(noise[s.measurement.type] * typical[k], noise["floor_pu"])
        if s.device != "virtual":
            sigma[k] *= scale
    return sigma


def draw_noise(sensors: Sequence[Sensor], sigma: np.ndarray, n_steps: int, cfg: Config,
               feeder_name: str) -> np.ndarray:
    """Gaussian noise (steps x sensors). Virtual measurements are exact, so theirs is zero."""
    rng = make_rng(cfg.require("seed"), feeder_name, "noise")
    noise = rng.standard_normal((n_steps, len(sensors))) * sigma
    noise[:, [s.device == "virtual" for s in sensors]] = 0.0
    return noise


def meter_of(feeder: FeederModel, sensor: Sensor) -> tuple:
    """The device a reading comes from: one PMU, one smart meter per bus, one sensor per line."""
    m = sensor.measurement
    if m.type in ("p_flow", "q_flow"):
        br = feeder.active_branches[m.index]
        return sensor.device, feeder.nodes[br.from_node].bus, feeder.nodes[br.to_node].bus
    return sensor.device, feeder.nodes[m.index].bus


def _outages(n_steps: int, share: float, shortest: int, longest: int, rng: np.random.Generator) -> np.ndarray:
    """True during outages of shortest..longest steps. The time between them is geometric, with the
    mean that gives this share. Starts long before the first step, so that the share holds from there."""
    mean = (shortest + longest) / 2
    lead = 100 * longest
    out, t = np.zeros(lead + n_steps, bool), 0
    while t < len(out):
        t += int(rng.geometric(share / (mean * (1 - share))))
        length = int(rng.integers(shortest, longest + 1))
        out[t : t + length] = True
        t += length
    return out[lead:]


def draw_missing_mask(feeder: FeederModel, sensors: Sequence[Sensor], n_steps: int, cfg: Config) -> np.ndarray:
    """True where a reading is missing. Virtual measurements are never missing.

    random: every reading is lost on its own. A larger share loses the same readings and more.
    bursts: a device stops for a while and all its readings are lost together.
    """
    share = cfg.require("measurement.missing_fraction")
    how = cfg.require("measurement").get("missing", {"pattern": "random"})
    rng = make_rng(cfg.require("seed"), feeder.name, "missing")
    if how["pattern"] == "random":
        mask = rng.random((n_steps, len(sensors))) < share
    elif how["pattern"] == "bursts":
        per_hour = 60 / cfg.require("profiles.resolution_minutes")
        shortest, longest = (round(h * per_hour) for h in how["outage_hours"])
        device = [meter_of(feeder, s) for s in sensors]
        lost = {d: _outages(n_steps, share, shortest, longest, rng) for d in dict.fromkeys(device)}
        mask = np.column_stack([lost[d] for d in device])
    else:
        raise ValueError(f"unknown missing-data pattern {how['pattern']!r}")
    mask[:, [s.device == "virtual" for s in sensors]] = False
    return mask


def describe(feeder: FeederModel, sensors: Sequence[Sensor], sigma: np.ndarray) -> list[dict]:
    """Measurement list for the metadata, in column order."""
    out = []
    for s, sd in zip(sensors, sigma):
        m = s.measurement
        row = {"id": measurement_id(feeder, m), "type": m.type, "device": s.device, "sigma": float(sd)}
        if m.type in ("p_flow", "q_flow"):
            br = feeder.active_branches[m.index]
            node = feeder.nodes[br.from_node]
            row |= {"branch": br.id, "to_bus": feeder.nodes[br.to_node].bus}
        else:
            node = feeder.nodes[m.index]
        out.append(row | {"bus": node.bus, "phase": node.phase})
    return out


def training_rows(index: pd.DatetimeIndex, cfg: Config) -> np.ndarray:
    return index.month.isin(cfg.require("splits.train_months"))
