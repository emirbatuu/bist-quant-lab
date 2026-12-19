"""Testler icin ortak fixture'lar: gercek yfinance cagrisi olmadan sentetik OHLCV verisi."""
import numpy as np
import pandas as pd
import pytest


def _make_ohlcv(n: int = 300, seed: int = 42, start_price: float = 100.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n)
    returns = rng.normal(loc=0.0003, scale=0.02, size=n)
    close = start_price * np.cumprod(1 + returns)

    high = close * (1 + np.abs(rng.normal(0, 0.01, n)))
    low = close * (1 - np.abs(rng.normal(0, 0.01, n)))
    open_ = low + (high - low) * rng.uniform(0, 1, n)
    volume = rng.integers(1_000_000, 5_000_000, n).astype(float)

    df = pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=dates,
    )
    df.index.name = "Date"
    return df


@pytest.fixture
def sample_ohlcv() -> pd.DataFrame:
    return _make_ohlcv(seed=42)


@pytest.fixture
def sample_benchmark_ohlcv() -> pd.DataFrame:
    return _make_ohlcv(seed=99, start_price=10000.0)
