"""Risk skorlama: her hisse için 0-100 arası bir risk skoru üretir.

Skor bileşenleri:
  - volatilite: ATR / fiyat oranı
  - beta: BIST100 (benchmark) endeksine göre
  - likidite: ortalama günlük islem hacmi (TL) / piyasa değeri (turnover)
  - drawdown: son 30 günlük maksimum düşüş

Yüksek skor = yüksek risk. Config'teki min_score/max_score aralığı
"orta-yüksek risk" profiline uygun hisseleri filtrelemek için kullanılır.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import yfinance as yf


@dataclass
class RiskScore:
    ticker: str
    score: float
    volatility_pct: float
    beta: float | None
    liquidity_turnover_pct: float | None
    max_drawdown_30d_pct: float
    components: dict[str, float]

    @property
    def in_range(self) -> bool:
        return True  # filtreleme risk_scorer.filter_by_range ile yapılır


def _clip_scale(value: float, low: float, high: float) -> float:
    """value'yu [low, high] araligindan 0-100'e olcekler."""
    if pd.isna(value):
        return 50.0  # veri yoksa notr skor
    scaled = (value - low) / (high - low) * 100
    return float(np.clip(scaled, 0, 100))


def compute_atr_volatility(df: pd.DataFrame) -> float:
    """Son ATR_14 / son kapanis fiyati, yuzde olarak."""
    if "ATR_14" not in df.columns or df.empty:
        return float("nan")
    last = df.iloc[-1]
    if last["Close"] == 0 or pd.isna(last["ATR_14"]):
        return float("nan")
    return float(last["ATR_14"] / last["Close"] * 100)


def compute_beta(stock_df: pd.DataFrame, benchmark_df: pd.DataFrame,
                  window: int = 252) -> float | None:
    """Gunluk getiriler uzerinden kovaryans/varyans ile beta hesaplar."""
    stock_ret = stock_df["Close"].pct_change().tail(window)
    bench_ret = benchmark_df["Close"].pct_change().tail(window)

    joined = pd.concat([stock_ret, bench_ret], axis=1, join="inner").dropna()
    joined.columns = ["stock", "bench"]
    if len(joined) < 30 or joined["bench"].var() == 0:
        return None

    cov = joined["stock"].cov(joined["bench"])
    var = joined["bench"].var()
    return float(cov / var)


def compute_liquidity_turnover(df: pd.DataFrame, market_cap: float | None,
                                window: int = 20) -> float | None:
    """Ortalama gunluk islem hacmi (TL) / piyasa degeri, yuzde olarak (gunluk devir hizi)."""
    if market_cap is None or market_cap == 0 or df.empty:
        return None
    avg_turnover_value = (df["Close"] * df["Volume"]).tail(window).mean()
    return float(avg_turnover_value / market_cap * 100)


def compute_max_drawdown(df: pd.DataFrame, window: int = 30) -> float:
    """Son N gunun maksimum drawdown'u, yuzde olarak (negatif deger)."""
    recent = df["Close"].tail(window)
    if recent.empty:
        return 0.0
    running_max = recent.cummax()
    drawdown = (recent - running_max) / running_max
    return float(drawdown.min() * 100)


def fetch_market_cap(ticker: str) -> float | None:
    try:
        info = yf.Ticker(ticker).get_info()
        return info.get("marketCap")
    except Exception:
        return None


def score_ticker(ticker: str, analyzed_df: pd.DataFrame, benchmark_df: pd.DataFrame,
                  weights: dict[str, float] | None = None,
                  market_cap: float | None = None) -> RiskScore:
    weights = weights or {
        "volatility": 0.35, "beta": 0.25, "liquidity": 0.20, "drawdown": 0.20,
    }

    volatility_pct = compute_atr_volatility(analyzed_df)
    beta = compute_beta(analyzed_df, benchmark_df)
    if market_cap is None:
        market_cap = fetch_market_cap(ticker)
    liquidity_turnover_pct = compute_liquidity_turnover(analyzed_df, market_cap)
    max_dd_pct = compute_max_drawdown(analyzed_df)

    # Bilesenleri 0-100 risk olcegine cevir (yuksek = riskli)
    vol_component = _clip_scale(volatility_pct, low=0.5, high=6.0)
    beta_component = _clip_scale(beta if beta is not None else float("nan"), low=0.3, high=2.0)
    # Dusuk devir hizi (likidite riski yuksek) -> yuksek skor, bu yuzden ters cevir
    liquidity_component = 100 - _clip_scale(
        liquidity_turnover_pct if liquidity_turnover_pct is not None else float("nan"),
        low=0.05, high=2.0,
    )
    drawdown_component = _clip_scale(abs(max_dd_pct), low=0.0, high=25.0)

    components = {
        "volatility": vol_component,
        "beta": beta_component,
        "liquidity": liquidity_component,
        "drawdown": drawdown_component,
    }
    total = sum(components[k] * weights[k] for k in weights)

    return RiskScore(
        ticker=ticker,
        score=round(total, 2),
        volatility_pct=round(volatility_pct, 2) if not pd.isna(volatility_pct) else None,
        beta=round(beta, 2) if beta is not None else None,
        liquidity_turnover_pct=round(liquidity_turnover_pct, 3) if liquidity_turnover_pct is not None else None,
        max_drawdown_30d_pct=round(max_dd_pct, 2),
        components={k: round(v, 1) for k, v in components.items()},
    )


def filter_by_range(scores: list[RiskScore], min_score: float, max_score: float) -> list[RiskScore]:
    return [s for s in scores if min_score <= s.score <= max_score]


if __name__ == "__main__":
    from bist_bot.data_fetcher import DataFetcher
    from bist_bot.technical_analysis import analyze

    fetcher = DataFetcher(db_path="data/bist_data.db")
    ticker = "THYAO.IS"
    benchmark_ticker = "XU100.IS"

    df = analyze(fetcher.fetch(ticker))
    bench_df = fetcher.fetch(benchmark_ticker)

    result = score_ticker(ticker, df, bench_df)
    print(f"\n{ticker} risk skoru: {result.score}")
    print(f"  Volatilite (ATR/Fiyat %): {result.volatility_pct}")
    print(f"  Beta: {result.beta}")
    print(f"  Likidite (devir hizi %): {result.liquidity_turnover_pct}")
    print(f"  Son 30 gun max drawdown %: {result.max_drawdown_30d_pct}")
    print(f"  Bilesenler: {result.components}")
