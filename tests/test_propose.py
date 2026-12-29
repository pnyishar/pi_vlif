import pytest

from sim.profiles.propose import pick

KEYS = [f"x/load_data/res_{i}.parquet" for i in range(30)] + ["x/load_data/com_5.parquet"]


def test_pick_is_reproducible_unique_and_order_independent():
    a = pick(KEYS, "res", 10, seed=1)
    assert a == pick(KEYS[::-1], "res", 10, seed=1)
    assert len(set(a)) == 10 and all("/res_" in k for k in a)
    assert a != pick(KEYS, "res", 10, seed=2)


def test_pick_rejects_too_few_profiles():
    with pytest.raises(ValueError):
        pick(KEYS, "com", 2, seed=1)
