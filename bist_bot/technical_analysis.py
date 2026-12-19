"""Teknik analiz motoru: trend, momentum, volatilite, hacim, destek/direnç."""
from __future__ import annotations

import pandas as pd
import pandas_ta as ta


def add_trend_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for period in (9, 21, 50, 200):
        df[f"EMA_{period}"] = ta.ema(df["Close"], length=period)

    macd = ta.macd(df["Close"])
    if macd is not None:
        df = df.join(macd)

    adx = ta.adx(df["High"], df["Low"], df["Close"])
    if adx is not None:
        df = df.join(adx)

    return df


def add_momentum_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["RSI_14"] = ta.rsi(df["Close"], length=14)

    stochrsi = ta.stochrsi(df["Close"])
    if stochrsi is not None:
        df = df.join(stochrsi)

    return df


def add_volatility_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    bbands = ta.bbands(df["Close"], length=20)
    if bbands is not None:
        df = df.join(bbands)

    df["ATR_14"] = ta.atr(df["High"], df["Low"], df["Close"], length=14)
    return df


def add_volume_indicators(df: pd.DataFrame, avg_window: int = 20,
                           spike_multiplier: float = 1.5) -> pd.DataFrame:
    df = df.copy()
    df["OBV"] = ta.obv(df["Close"], df["Volume"])

    vwap_df = ta.vwap(df["High"], df["Low"], df["Close"], df["Volume"])
    if vwap_df is not None:
        df["VWAP"] = vwap_df if isinstance(vwap_df, pd.Series) else vwap_df.iloc[:, 0]

    df["Volume_Avg"] = df["Volume"].rolling(window=avg_window).mean()
    df["Volume_Spike"] = df["Volume"] > (df["Volume_Avg"] * spike_multiplier)
    return df


def add_support_resistance(df: pd.DataFrame, lookback: int = 20) -> pd.DataFrame:
    """Son N günün high/low'una göre destek/direnç ve klasik pivot noktası."""
    df = df.copy()
    df["Resistance"] = df["High"].rolling(window=lookback).max()
    df["Support"] = df["Low"].rolling(window=lookback).min()

    prev = df.shift(1)
    pivot = (prev["High"] + prev["Low"] + prev["Close"]) / 3
    df["Pivot"] = pivot
    df["Pivot_R1"] = 2 * pivot - prev["Low"]
    df["Pivot_S1"] = 2 * pivot - prev["High"]
    return df


def analyze(df: pd.DataFrame, volume_avg_window: int = 20,
            volume_spike_multiplier: float = 1.5,
            sr_lookback: int = 20) -> pd.DataFrame:
    """Tüm teknik indikatörleri sırayla hesaplayıp tek bir DataFrame döner."""
    if df.empty:
        return df

    df = add_trend_indicators(df)
    df = add_momentum_indicators(df)
    df = add_volatility_indicators(df)
    df = add_volume_indicators(df, avg_window=volume_avg_window,
                                spike_multiplier=volume_spike_multiplier)
    df = add_support_resistance(df, lookback=sr_lookback)
    return df


if __name__ == "__main__":
    from bist_bot.data_fetcher import DataFetcher

    fetcher = DataFetcher(db_path="data/bist_data.db")
    ticker = "THYAO.IS"
    df = fetcher.fetch(ticker)
    result = analyze(df)

    print(f"\n{ticker} - son satir teknik gostergeler:")
    last = result.iloc[-1]
    cols = ["Close", "EMA_9", "EMA_21", "EMA_50", "EMA_200", "RSI_14",
            "ATR_14", "Volume_Spike", "Support", "Resistance"]
    print(last[[c for c in cols if c in result.columns]])
