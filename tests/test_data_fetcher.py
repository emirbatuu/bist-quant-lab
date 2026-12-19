from bist_bot.data_fetcher import DataFetcher


def test_fetch_caches_and_reuses(tmp_path, sample_ohlcv, monkeypatch):
    calls = {"count": 0}

    def fake_download(*args, **kwargs):
        calls["count"] += 1
        return sample_ohlcv.copy()

    monkeypatch.setattr("bist_bot.data_fetcher.yf.download", fake_download)

    fetcher = DataFetcher(db_path=tmp_path / "test.db", max_cache_age_hours=12)
    df1 = fetcher.fetch("TEST.IS")
    df2 = fetcher.fetch("TEST.IS")

    assert calls["count"] == 1  # ikinci cagri cache'ten gelmeli
    assert len(df1) == len(df2) == len(sample_ohlcv)


def test_fetch_force_refresh_bypasses_cache(tmp_path, sample_ohlcv, monkeypatch):
    calls = {"count": 0}

    def fake_download(*args, **kwargs):
        calls["count"] += 1
        return sample_ohlcv.copy()

    monkeypatch.setattr("bist_bot.data_fetcher.yf.download", fake_download)

    fetcher = DataFetcher(db_path=tmp_path / "test.db")
    fetcher.fetch("TEST.IS")
    fetcher.fetch("TEST.IS", force_refresh=True)

    assert calls["count"] == 2


def test_check_quality_detects_zero_volume(sample_ohlcv):
    df = sample_ohlcv.copy()
    df.iloc[5, df.columns.get_loc("Volume")] = 0

    report = DataFetcher.check_quality("TEST.IS", df)

    assert not report.is_clean
    assert len(report.zero_volume_days) == 1


def test_check_quality_empty_df():
    import pandas as pd

    report = DataFetcher.check_quality("TEST.IS", pd.DataFrame())

    assert report.is_clean
    assert report.row_count == 0
