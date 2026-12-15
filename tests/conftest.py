from pathlib import Path

import pytest

from samesame.generator import generate, load_batch, load_truth


@pytest.fixture(scope="session")
def small_data(tmp_path_factory) -> Path:
    """A small admissions registry plus four batches (fast), generated once per test session."""
    d = tmp_path_factory.mktemp("data")
    generate(d, seed=7, n_people=250, batches=5)
    return d


@pytest.fixture(scope="session")
def batch2(small_data):
    registry, incoming = load_batch(small_data, 2)
    return registry, incoming, load_truth(small_data)


@pytest.fixture(scope="session")
def batch5(small_data):
    registry, incoming = load_batch(small_data, 5)
    return registry, incoming, load_truth(small_data)

