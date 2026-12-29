from sim.config import Config
from sim.feeders.base import FeederModel


def load_feeder(cfg: Config) -> FeederModel:
    name = cfg.require("feeder.name")
    if name == "ieee33":
        from sim.feeders.ieee33 import IEEE33Feeder

        return IEEE33Feeder(cfg)
    if name == "ieee123":
        from sim.feeders.ieee123 import IEEE123Feeder

        return IEEE123Feeder(cfg)
    raise NotImplementedError(f"feeder {name!r} is not built yet")
