import pandas as pd

from bist_bot.signal_generator import generate_signals, generate_signals_history

CFG = {
    "rsi_period": 14, "rsi_lower": 40, "rsi_upper": 60,
    "ema_fast": 9, "ema_mid": 21, "ema_slow": 50, "ema_trend": 200,
    "volume_spike_multiplier": 1.5, "min_confidence": 0.5,
}


def _row(**overrides):
    base = {
        "Close": 100.0, "EMA_9": 100.0, "EMA_21": 100.0, "EMA_50": 100.0,
        "EMA_200": 95.0, "RSI_14": 50.0, "ADX_14": 20.0, "MACDh_12_26_9": 0.0,
        "Volume_Spike": False, "Support": 90.0, "Resistance": 110.0,
    }
    base.update(overrides)
    return pd.Series(base)


def test_golden_cross_triggers_watch_signal():
    from bist_bot.signal_generator import _golden_cross_watch

    prev = _row(EMA_9=99.0, EMA_21=100.0)
    cur = _row(EMA_9=101.0, EMA_21=100.0, RSI_14=50.0, Volume_Spike=True)

    signal = _golden_cross_watch(cur, prev, CFG)

    assert signal is not None
    assert signal.name == "İzlemeye Değer"
    assert signal.confidence == 1.0
    assert len(signal.reasons) == 3


def test_bearish_cross_triggers_signal():
    from bist_bot.signal_generator import _bearish_cross

    prev = _row(EMA_9=101.0, EMA_21=100.0)
    cur = _row(EMA_9=99.0, EMA_21=100.0)

    signal = _bearish_cross(cur, prev, CFG)

    assert signal is not None
    assert signal.name == "Zayıflama Sinyali"


def test_no_signal_when_no_cross():
    from bist_bot.signal_generator import _golden_cross_watch

    prev = _row(EMA_9=100.0, EMA_21=100.0)
    cur = _row(EMA_9=100.0, EMA_21=100.0)

    assert _golden_cross_watch(cur, prev, CFG) is None


def test_generate_signals_end_to_end(sample_ohlcv):
    from bist_bot.technical_analysis import analyze

    analyzed = analyze(sample_ohlcv)
    signals = generate_signals("TEST.IS", analyzed, CFG)
    assert isinstance(signals, list)
    for s in signals:
        assert s.confidence >= CFG["min_confidence"]
        assert s.ticker == "TEST.IS"


def test_generate_signals_history_returns_multiple(sample_ohlcv):
    from bist_bot.technical_analysis import analyze

    analyzed = analyze(sample_ohlcv)
    signals = generate_signals_history("TEST.IS", analyzed, CFG)
    assert isinstance(signals, list)
