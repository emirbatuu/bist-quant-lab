"""Kural bazli, aciklanabilir sinyal uretim motoru (ML degil).

Her sinyalin bir guven skoru (0-1) ve hangi kurallarin tetiklendigini
anlatan bir gerekce listesi vardir.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class Signal:
    ticker: str
    date: str
    name: str
    confidence: float
    reasons: list[str] = field(default_factory=list)

    @property
    def rationale(self) -> str:
        return "; ".join(self.reasons)


def _crossed_above(prev_fast: float, prev_slow: float, cur_fast: float, cur_slow: float) -> bool:
    return prev_fast <= prev_slow and cur_fast > cur_slow


def _crossed_below(prev_fast: float, prev_slow: float, cur_fast: float, cur_slow: float) -> bool:
    return prev_fast >= prev_slow and cur_fast < cur_slow


def _golden_cross_watch(cur, prev, cfg: dict) -> Signal | None:
    """EMA hizli/orta golden cross + RSI notr bant + hacim artisi = 'İzlemeye Değer'."""
    fast, mid = cfg["ema_fast"], cfg["ema_mid"]
    fast_col, mid_col = f"EMA_{fast}", f"EMA_{mid}"
    if fast_col not in cur or mid_col not in cur:
        return None

    crossed = _crossed_above(prev[fast_col], prev[mid_col], cur[fast_col], cur[mid_col])
    if not crossed:
        return None

    reasons = [f"EMA{fast} EMA{mid} yukari kesti (golden cross)"]
    confidence = 0.5

    rsi = cur.get("RSI_14")
    if rsi is not None and cfg["rsi_lower"] <= rsi <= cfg["rsi_upper"]:
        reasons.append(f"RSI notr bantta ({rsi:.1f}, {cfg['rsi_lower']}-{cfg['rsi_upper']})")
        confidence += 0.25

    if cur.get("Volume_Spike"):
        reasons.append("hacimde anormal artis var")
        confidence += 0.25

    return Signal(ticker="", date="", name="İzlemeye Değer",
                  confidence=min(confidence, 1.0), reasons=reasons)


def _bearish_cross(cur, prev, cfg: dict) -> Signal | None:
    """EMA hizli/orta death cross = 'Zayiflama Sinyali'."""
    fast, mid = cfg["ema_fast"], cfg["ema_mid"]
    fast_col, mid_col = f"EMA_{fast}", f"EMA_{mid}"
    if fast_col not in cur or mid_col not in cur:
        return None

    crossed = _crossed_below(prev[fast_col], prev[mid_col], cur[fast_col], cur[mid_col])
    if not crossed:
        return None

    reasons = [f"EMA{fast} EMA{mid} asagi kesti (death cross)"]
    confidence = 0.5

    rsi = cur.get("RSI_14")
    if rsi is not None and rsi < cfg["rsi_lower"]:
        reasons.append(f"RSI zayif bolgede ({rsi:.1f})")
        confidence += 0.25

    if cur.get("Volume_Spike"):
        reasons.append("hacimde anormal artis var (satis baskisi olabilir)")
        confidence += 0.25

    return Signal(ticker="", date="", name="Zayıflama Sinyali",
                  confidence=min(confidence, 1.0), reasons=reasons)


def _oversold_bounce(cur, prev, cfg: dict) -> Signal | None:
    """RSI asiri satimdan yukari donuyor + fiyat destege yakin = 'Tepki Potansiyeli'."""
    rsi, prev_rsi = cur.get("RSI_14"), prev.get("RSI_14")
    if rsi is None or prev_rsi is None:
        return None
    if not (prev_rsi < 30 and rsi >= prev_rsi):
        return None

    reasons = [f"RSI asiri satimdan donuyor ({prev_rsi:.1f} -> {rsi:.1f})"]
    confidence = 0.4

    support = cur.get("Support")
    if support is not None and cur["Close"] <= support * 1.03:
        reasons.append("fiyat destek seviyesine yakin")
        confidence += 0.3

    if cur.get("Volume_Spike"):
        reasons.append("hacimde anormal artis var")
        confidence += 0.2

    return Signal(ticker="", date="", name="Tepki Potansiyeli",
                  confidence=min(confidence, 1.0), reasons=reasons)


def _overbought_zone(cur, prev, cfg: dict) -> Signal | None:
    """RSI asiri alimda + fiyat direnc bolgesinde = 'Kar Realizasyonu Bölgesi'."""
    rsi = cur.get("RSI_14")
    if rsi is None or rsi < cfg["rsi_upper"] + 10:
        return None

    reasons = [f"RSI asiri alim bolgesinde ({rsi:.1f})"]
    confidence = 0.4

    resistance = cur.get("Resistance")
    if resistance is not None and cur["Close"] >= resistance * 0.97:
        reasons.append("fiyat direnc seviyesine yakin")
        confidence += 0.3

    return Signal(ticker="", date="", name="Kar Realizasyonu Bölgesi",
                  confidence=min(confidence, 1.0), reasons=reasons)


def _strong_trend(cur, prev, cfg: dict) -> Signal | None:
    """Fiyat EMA200 uzerinde + ADX guclu trend + MACD histogram pozitif = 'Güçlü Trend'."""
    trend_col = f"EMA_{cfg['ema_trend']}"
    ema_trend = cur.get(trend_col)
    adx = cur.get("ADX_14")
    macd_hist = cur.get("MACDh_12_26_9")

    if ema_trend is None or adx is None:
        return None
    if not (cur["Close"] > ema_trend and adx > 25):
        return None

    reasons = [f"fiyat EMA{cfg['ema_trend']} uzerinde", f"ADX guclu trend gosteriyor ({adx:.1f})"]
    confidence = 0.5

    if macd_hist is not None and macd_hist > 0:
        reasons.append("MACD histogram pozitif")
        confidence += 0.3

    return Signal(ticker="", date="", name="Güçlü Trend",
                  confidence=min(confidence, 1.0), reasons=reasons)


_RULES = [_golden_cross_watch, _bearish_cross, _oversold_bounce, _overbought_zone, _strong_trend]


def generate_signals(ticker: str, df: pd.DataFrame, cfg: dict) -> list[Signal]:
    """Analiz edilmis (teknik gostergeli) df'nin son satirina kurallari uygular."""
    if len(df) < 2:
        return []

    cur, prev = df.iloc[-1], df.iloc[-2]
    date = df.index[-1].strftime("%Y-%m-%d")

    signals = []
    for rule in _RULES:
        result = rule(cur, prev, cfg)
        if result is not None and result.confidence >= cfg.get("min_confidence", 0.5):
            result.ticker = ticker
            result.date = date
            signals.append(result)

    return signals


def generate_signals_history(ticker: str, df: pd.DataFrame, cfg: dict) -> list[Signal]:
    """Backtest icin: her gun icin kurallari calistirip tum tarihsel sinyalleri dondurur."""
    all_signals = []
    for i in range(1, len(df)):
        window = df.iloc[: i + 1]
        cur, prev = window.iloc[-1], window.iloc[-2]
        date = window.index[-1].strftime("%Y-%m-%d")
        for rule in _RULES:
            result = rule(cur, prev, cfg)
            if result is not None and result.confidence >= cfg.get("min_confidence", 0.5):
                result.ticker = ticker
                result.date = date
                all_signals.append(result)
    return all_signals


if __name__ == "__main__":
    from bist_bot.data_fetcher import DataFetcher
    from bist_bot.technical_analysis import analyze

    cfg = {
        "rsi_period": 14, "rsi_lower": 40, "rsi_upper": 60,
        "ema_fast": 9, "ema_mid": 21, "ema_slow": 50, "ema_trend": 200,
        "volume_spike_multiplier": 1.5, "min_confidence": 0.5,
    }

    fetcher = DataFetcher(db_path="data/bist_data.db")
    ticker = "THYAO.IS"
    df = analyze(fetcher.fetch(ticker))

    signals = generate_signals(ticker, df, cfg)
    if not signals:
        print(f"\n{ticker} icin bugun tetiklenen sinyal yok.")
    for s in signals:
        print(f"\n[{s.ticker}] {s.date} -> {s.name} (guven: {s.confidence:.2f})")
        print(f"  Gerekce: {s.rationale}")
