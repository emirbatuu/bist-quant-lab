"""BIST hisseleri için OHLCV veri katmanı.

yfinance üzerinden veri çeker, SQLite'a cache'ler ve eksik/hatalı
(gün atlaması, sıfır hacim vb.) veriyi tespit eder.
"""
from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS ohlcv (
    ticker TEXT NOT NULL,
    date TEXT NOT NULL,
    open REAL,
    high REAL,
    low REAL,
    close REAL,
    volume INTEGER,
    PRIMARY KEY (ticker, date)
);

CREATE TABLE IF NOT EXISTS fetch_log (
    ticker TEXT PRIMARY KEY,
    last_fetched_at TEXT NOT NULL
);
"""


@dataclass
class DataQualityReport:
    """Bir hissenin çekilen verisindeki kalite sorunlarını özetler."""

    ticker: str
    missing_days: list[str]
    zero_volume_days: list[str]
    row_count: int

    @property
    def is_clean(self) -> bool:
        return not self.missing_days and not self.zero_volume_days


class DataFetcher:
    """BIST hisseleri için OHLCV verisini çeker ve SQLite'ta cache'ler."""

    def __init__(self, db_path: str | Path = "data/bist_data.db",
                 history_period: str = "2y", interval: str = "1d",
                 max_cache_age_hours: int = 12):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.history_period = history_period
        self.interval = interval
        self.max_cache_age_hours = max_cache_age_hours
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    def _is_cache_fresh(self, ticker: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT last_fetched_at FROM fetch_log WHERE ticker = ?", (ticker,)
            ).fetchone()
        if row is None:
            return False
        last_fetched = datetime.fromisoformat(row[0])
        return datetime.now() - last_fetched < timedelta(hours=self.max_cache_age_hours)

    def _load_from_cache(self, ticker: str) -> pd.DataFrame:
        with self._connect() as conn:
            df = pd.read_sql_query(
                "SELECT date, open, high, low, close, volume FROM ohlcv "
                "WHERE ticker = ? ORDER BY date",
                conn, params=(ticker,), parse_dates=["date"],
            )
        df.set_index("date", inplace=True)
        df.columns = [c.capitalize() for c in df.columns]
        return df

    def _save_to_cache(self, ticker: str, df: pd.DataFrame) -> None:
        rows = [
            (ticker, idx.strftime("%Y-%m-%d"), float(r.Open), float(r.High),
             float(r.Low), float(r.Close), int(r.Volume))
            for idx, r in df.iterrows()
        ]
        with self._connect() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO ohlcv "
                "(ticker, date, open, high, low, close, volume) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
            conn.execute(
                "INSERT OR REPLACE INTO fetch_log (ticker, last_fetched_at) "
                "VALUES (?, ?)",
                (ticker, datetime.now().isoformat()),
            )

    def fetch(self, ticker: str, force_refresh: bool = False) -> pd.DataFrame:
        """Bir hisse için OHLCV verisini döndürür (cache'ten veya yfinance'den)."""
        if not force_refresh and self._is_cache_fresh(ticker):
            logger.info("%s icin cache kullaniliyor", ticker)
            df = self._load_from_cache(ticker)
            if not df.empty:
                return df

        logger.info("%s icin yfinance'den veri cekiliyor", ticker)
        df = yf.download(
            ticker, period=self.history_period, interval=self.interval,
            progress=False, auto_adjust=True,
        )
        if df.empty:
            logger.warning("%s icin veri bulunamadi", ticker)
            return df

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(how="all")
        self._save_to_cache(ticker, df)
        return df

    def fetch_many(self, tickers: list[str], force_refresh: bool = False) -> dict[str, pd.DataFrame]:
        result = {}
        for ticker in tickers:
            try:
                result[ticker] = self.fetch(ticker, force_refresh=force_refresh)
            except Exception:
                logger.exception("%s icin veri cekilirken hata olustu", ticker)
        return result

    @staticmethod
    def check_quality(ticker: str, df: pd.DataFrame) -> DataQualityReport:
        """Eksik iş günü ve sıfır hacim kontrolü yapar."""
        if df.empty:
            return DataQualityReport(ticker=ticker, missing_days=[], zero_volume_days=[], row_count=0)

        expected_days = pd.bdate_range(df.index.min(), df.index.max())
        missing = sorted(set(expected_days) - set(df.index))
        zero_volume = df.index[df["Volume"] == 0]

        return DataQualityReport(
            ticker=ticker,
            missing_days=[d.strftime("%Y-%m-%d") for d in missing],
            zero_volume_days=[d.strftime("%Y-%m-%d") for d in zero_volume],
            row_count=len(df),
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    fetcher = DataFetcher(db_path="data/bist_data.db")
    ticker = "THYAO.IS"

    df = fetcher.fetch(ticker)
    print(f"\n{ticker} - {len(df)} satir cekildi")
    print(df.tail())

    report = fetcher.check_quality(ticker, df)
    print(f"\nVeri kalitesi: temiz={report.is_clean}, "
          f"eksik_gun={len(report.missing_days)}, sifir_hacim={len(report.zero_volume_days)}")

    df_cached = fetcher.fetch(ticker)
    print(f"\nCache'ten tekrar cekildi: {len(df_cached)} satir (fark: {len(df) - len(df_cached)})")
