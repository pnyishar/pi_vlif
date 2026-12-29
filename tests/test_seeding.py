import numpy as np
import pytest

from sim.seeding import make_rng


def draw(*args):
    return make_rng(*args).standard_normal(8)


def test_same_stream_is_reproducible():
    np.testing.assert_array_equal(draw(1, "33bus", "noise"), draw(1, "33bus", "noise"))


@pytest.mark.parametrize(
    "other", [(2, "a", 1), (1, "a", 2), (1, "a", "1"), (1, "a"), (1, "a1"), (1, 1, "a")]
)
def test_different_seed_or_name_gives_different_stream(other):
    assert not np.array_equal(draw(1, "a", 1), draw(*other))


def test_unnamed_stream_is_rejected():
    with pytest.raises(ValueError):
        make_rng(1)


def test_stream_values_are_frozen():
    """Fails if a numpy or code change would silently alter the dataset."""
    got = make_rng(20260101, "regression").integers(0, 2**32, size=3).tolist()
    assert got == FROZEN


FROZEN = [1107549760, 3512325259, 3018633311]
