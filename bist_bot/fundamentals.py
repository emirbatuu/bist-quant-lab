"""Temel veri entegrasyonu (opsiyonel).

yfinance uzerinden mevcutsa F/K, PD/DD, temettu verimi gibi oranlari ceker
ve sektor bazli karsilastirma yapar. BIST hisselerinde bu veriler siklikla
eksik/gecikmeli olabilir; bu yuzden her alan None-safe tutulur.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import yfinance as yf


@dataclass
class Fundamentals:
    ticker: str
    sector: str | None
    pe_ratio: float | None       # F/K
    pb_ratio: float | None       # PD/DD
    dividend_yield: float | None  # temettu verimi (%)
    market_cap: float | None


def fetch_fundamentals(ticker: str) -> Fundamentals:
    try:
        info = yf.Ticker(ticker).get_info()
    except Exception:
        info = {}

    dividend_yield = info.get("dividendYield")
    if dividend_yield is not None:
        dividend_yield = dividend_yield * 100 if dividend_yield < 1 else dividend_yield

    return Fundamentals(
        ticker=ticker,
        sector=info.get("sector"),
        pe_ratio=info.get("trailingPE"),
        pb_ratio=info.get("priceToBook"),
        dividend_yield=dividend_yield,
        market_cap=info.get("marketCap"),
    )


def fetch_many(tickers: list[str]) -> dict[str, Fundamentals]:
    return {t: fetch_fundamentals(t) for t in tickers}


def compare_by_sector(fundamentals: dict[str, Fundamentals]) -> pd.DataFrame:
    """Sektor bazinda F/K ve PD/DD ortalamalarina gore karsilastirma tablosu."""
    rows = [
        {
            "ticker": f.ticker, "sector": f.sector, "pe_ratio": f.pe_ratio,
            "pb_ratio": f.pb_ratio, "dividend_yield": f.dividend_yield,
        }
        for f in fundamentals.values()
    ]
    df = pd.DataFrame(rows)
    if df.empty or "sector" not in df:
        return df

    sector_avg = df.groupby("sector")[["pe_ratio", "pb_ratio"]].transform("mean")
    df["pe_vs_sector"] = df["pe_ratio"] - sector_avg["pe_ratio"]
    df["pb_vs_sector"] = df["pb_ratio"] - sector_avg["pb_ratio"]
    return df


if __name__ == "__main__":
    tickers = ["THYAO.IS", "GARAN.IS", "ASELS.IS"]
    data = fetch_many(tickers)
    for t, f in data.items():
        print(f"\n{t}: sektor={f.sector}, F/K={f.pe_ratio}, PD/DD={f.pb_ratio}, "
              f"temettu_verimi={f.dividend_yield}, piyasa_degeri={f.market_cap}")

    print("\nSektor karsilastirmasi:")
    print(compare_by_sector(data))
