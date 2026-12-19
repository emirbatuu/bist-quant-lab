from bist_bot.technical_analysis import analyze


def test_analyze_adds_expected_columns(sample_ohlcv):
    result = analyze(sample_ohlcv)

    expected_cols = [
        "EMA_9", "EMA_21", "EMA_50", "EMA_200", "RSI_14", "ATR_14",
        "OBV", "Volume_Avg", "Volume_Spike", "Support", "Resistance", "Pivot",
    ]
    for col in expected_cols:
        assert col in result.columns

    assert len(result) == len(sample_ohlcv)


def test_analyze_empty_df_returns_empty():
    import pandas as pd

    result = analyze(pd.DataFrame())
    assert result.empty


def test_rsi_within_bounds(sample_ohlcv):
    result = analyze(sample_ohlcv)
    rsi = result["RSI_14"].dropna()
    assert (rsi >= 0).all() and (rsi <= 100).all()
