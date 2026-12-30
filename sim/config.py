"""YAML configuration loading.

Parameters are read with ``cfg.require("section.key")``. A missing or null
parameter raises, so nothing falls back to a hidden default in code.
"""
from __future__ import annotations

import hashlib
import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"


class ConfigError(ValueError):
    """Invalid, missing or undecided configuration value."""


class _Loader(yaml.SafeLoader):
    """SafeLoader that rejects duplicate keys and reads 1e-6 as a float."""

    def construct_mapping(self, node, deep=False):
        seen = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=True)
            if key in seen:
                raise ConfigError(f"duplicate key {key!r} at {key_node.start_mark}")
            seen.add(key)
        return super().construct_mapping(node, deep)


# PyYAML follows YAML 1.1, where "1e-6" (no dot) is a string.
_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"^[-+]?[0-9]+(?:\.[0-9]*)?[eE][-+]?[0-9]+$"),
    list("-+0123456789"),
)


class Config:
    """Read-only view of one configuration file."""

    def __init__(self, data: dict[str, Any], source: str = "<memory>"):
        if not isinstance(data, dict):
            raise ConfigError(f"{source}: top level must be a mapping")
        self._data = deepcopy(data)
        self.source = source

    def require(self, dotted_key: str) -> Any:
        """Return a parameter; raise if it is missing or null."""
        value: Any = self._data
        for part in dotted_key.split("."):
            if not isinstance(value, dict) or part not in value:
                raise ConfigError(f"{self.source}: missing parameter '{dotted_key}'")
            value = value[part]
        if value is None:
            raise ConfigError(f"{self.source}: parameter '{dotted_key}' is not decided yet (null)")
        return deepcopy(value)

    def to_dict(self) -> dict[str, Any]:
        return deepcopy(self._data)

    def hash(self) -> str:
        """SHA-256 of the content; independent of key order and comments."""
        text = json.dumps(self._data, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(text.encode()).hexdigest()


def load_config(name_or_path: str | Path) -> Config:
    """Load ``configs/<name>.yaml`` or an explicit .yaml path.

    ``<name>:<variant>`` applies a variant of configs/variants.yaml to it.
    """
    base, _, variant = str(name_or_path).partition(":")
    if variant:
        return _apply_variant(load_config(base), base, variant)
    path = Path(name_or_path)
    if path.suffix not in (".yaml", ".yml"):
        path = CONFIG_DIR / f"{name_or_path}.yaml"
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    with path.open(encoding="utf-8") as fh:
        return Config(yaml.load(fh, Loader=_Loader), source=str(path))


def _apply_variant(cfg: Config, base: str, name: str) -> Config:
    known = load_config("variants").to_dict()
    if name not in known or base not in known[name]["configs"]:
        raise ConfigError(f"no variant {name!r} for {base}")
    data = cfg.to_dict()
    for key, value in known[name]["set"].items():
        *path, leaf = key.split(".")
        section = data
        for part in path:
            if not isinstance(section.get(part), dict):
                raise ConfigError(f"variant {name!r}: no section '{key}' in {base}")
            section = section[part]
        section[leaf] = value
    data["variant"] = {"name": name, "first_step": known[name]["first_step"], "set": known[name]["set"]}
    return Config(data, source=f"{cfg.source}:{name}")


def _folder(cfg: Config, stage: str, base: bool) -> Path:
    feeder, variant = cfg.require("feeder.name"), cfg.to_dict().get("variant")
    root = REPO_ROOT / "data" / stage
    return root / feeder if base or variant is None else root / "variants" / f"{feeder}_{variant['name']}"


def interim_dir(cfg: Config, base: bool = False) -> Path:
    """Folder for intermediate results. ``base=True``: that of the base case of a variant."""
    return _folder(cfg, "interim", base)


def processed_dir(cfg: Config, base: bool = False) -> Path:
    """Folder of the finished dataset."""
    return _folder(cfg, "processed", base)
