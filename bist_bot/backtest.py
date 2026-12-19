"""Sinyal kurallarinin gecmis veri uzerindeki performansini test eder.

Basit metrikler: win rate, ortalama getiri, max drawdown, Sharpe benzeri oran.
"Alis" sinyalleri (İzlemeye Değer, Tepki Potansiyeli, Güçlü Trend) uzun pozisyon,
"satis/uyari" sinyalleri (Zayıflama Sinyali, Kar Realizasyonu Bölgesi) ters yonde
degerlendirilir.

Getiriler komisyon + kayma (slippage) maliyeti dusulerek hesaplanir (giris ve
cikis icin ayri ayri uygulanir, yani round-trip maliyet 2x tek yon maliyettir).
Kurallarin farkli zaman dilimlerinde tutarli calisip calismadigini gormek icin
walk-forward dogrulama (verinin ardisik parcalara bolunup ayri ayri test edilmesi)
saglanir - tek donemlik iyi sonuc, gelecekte tekrarlanacagi anlamina gelmez.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from bist_bot.signal_generator import Signal, generate_signals_history

_BULLISH_SIGNALS = {"İzlemeye Değer", "Tepki Potansiyeli", "Güçlü Trend"}


@dataclass
class Trade:
    ticker: str
    signal_name: str
    entry_date: str
    entry_price: float
    exit_date: str
    exit_price: float
    return_pct: float       # maliyet dusulmus, yon duzeltilmis (long pozitif = kazanc)
    gross_return_pct: float  # maliyet dusulmeden once, yon duzeltilmis


@dataclass
class BacktestResult:
    ticker: str
    holding_period: int
    trades: list[Trade] = field(default_factory=list)

    @property
    def win_rate_pct(self) -> float:
        if not self.trades:
            return 0.0
        wins = sum(1 for t in self.trades if t.return_pct > 0)
        return round(wins / len(self.trades) * 100, 1)

    @property
    def avg_return_pct(self) -> float:
        if not self.trades:
            return 0.0
        return round(float(np.mean([t.return_pct for t in self.trades])), 2)

    @property
    def avg_gross_return_pct(self) -> float:
        if not self.trades:
            return 0.0
        return round(float(np.mean([t.gross_return_pct for t in self.trades])), 2)

    @property
    def max_drawdown_pct(self) -> float:
        """Islemlerin kronolojik sirayla bilesik getirisinden hesaplanan max drawdown."""
        if not self.trades:
            return 0.0
        equity = [1.0]
        for t in sorted(self.trades, key=lambda x: x.entry_date):
            equity.append(equity[-1] * (1 + t.return_pct / 100))
        equity = np.array(equity)
        running_max = np.maximum.accumulate(equity)
        drawdown = (equity - running_max) / running_max
        return round(float(drawdown.min() * 100), 2)

    @property
    def sharpe_like(self) -> float:
        """Ortalama getiri / getiri std sapmasi (islem bazli, annualize edilmemis)."""
        if len(self.trades) < 2:
            return 0.0
        returns = [t.return_pct for t in self.trades]
        std = float(np.std(returns, ddof=1))
        if std == 0:
            return 0.0
        return round(float(np.mean(returns)) / std * math.sqrt(len(returns)), 2)

    def summary(self) -> dict:
        return {
            "ticker": self.ticker,
            "holding_period_days": self.holding_period,
            "trade_count": len(self.trades),
            "win_rate_pct": self.win_rate_pct,
            "avg_return_pct": self.avg_return_pct,
            "avg_gross_return_pct": self.avg_gross_return_pct,
            "max_drawdown_pct": self.max_drawdown_pct,
            "sharpe_like": self.sharpe_like,
        }


def run_backtest(ticker: str, analyzed_df: pd.DataFrame, cfg: dict,
                  holding_period: int = 5, commission_pct: float = 0.0,
                  slippage_pct: float = 0.0) -> BacktestResult:
    """cfg: sinyal kurallari config'i (rsi/ema esikleri vb, config.yaml['signals']).
    commission_pct/slippage_pct: tek yon (%) - giris ve cikiste ayri ayri uygulanir.
    """
    signals = generate_signals_history(ticker, analyzed_df, cfg)
    result = BacktestResult(ticker=ticker, holding_period=holding_period)
    round_trip_cost_pct = 2 * (commission_pct + slippage_pct)

    for signal in signals:
        entry_idx = analyzed_df.index.get_loc(pd.Timestamp(signal.date))
        exit_idx = entry_idx + holding_period
        if exit_idx >= len(analyzed_df):
            continue

        entry_price = float(analyzed_df.iloc[entry_idx]["Close"])
        exit_price = float(analyzed_df.iloc[exit_idx]["Close"])
        raw_return = (exit_price - entry_price) / entry_price * 100
        gross_return = raw_return if signal.name in _BULLISH_SIGNALS else -raw_return
        net_return = gross_return - round_trip_cost_pct

        result.trades.append(Trade(
            ticker=ticker, signal_name=signal.name,
            entry_date=signal.date,
            entry_price=entry_price,
            exit_date=analyzed_df.index[exit_idx].strftime("%Y-%m-%d"),
            exit_price=exit_price,
            return_pct=round(net_return, 2),
            gross_return_pct=round(gross_return, 2),
        ))

    return result


def run_backtest_many(tickers_data: dict[str, pd.DataFrame], cfg: dict,
                       holding_period: int = 5, commission_pct: float = 0.0,
                       slippage_pct: float = 0.0) -> pd.DataFrame:
    rows = [
        run_backtest(t, df, cfg, holding_period, commission_pct, slippage_pct).summary()
        for t, df in tickers_data.items()
    ]
    return pd.DataFrame(rows)


def walk_forward_validation(ticker: str, analyzed_df: pd.DataFrame, cfg: dict,
                             holding_period: int = 5, n_splits: int = 4,
                             commission_pct: float = 0.0, slippage_pct: float = 0.0) -> pd.DataFrame:
    """Veriyi kronolojik olarak n_splits ardisik parcaya bolup her parcada ayri
    performans hesaplar. Amac: kurallarin sadece tek bir 'sansli' donemde degil,
    farkli piyasa kosullarinda da tutarli calisip calismadigini gormek. Tum
    islemler tek seferde full_df uzerinde hesaplanir (gosterge lookback'i bozulmasin
    diye), sonra giris tarihine gore fold'lara dagitilir.
    """
    full_result = run_backtest(ticker, analyzed_df, cfg, holding_period, commission_pct, slippage_pct)
    if not full_result.trades or len(analyzed_df) < n_splits:
        return pd.DataFrame()

    date_folds = np.array_split(analyzed_df.index, n_splits)
    rows = []
    for i, fold_dates in enumerate(date_folds, start=1):
        start, end = fold_dates[0], fold_dates[-1]
        fold_trades = [
            t for t in full_result.trades
            if start <= pd.Timestamp(t.entry_date) <= end
        ]
        fold_result = BacktestResult(ticker=ticker, holding_period=holding_period, trades=fold_trades)
        summary = fold_result.summary()
        summary["fold"] = i
        summary["period"] = f"{start.strftime('%Y-%m-%d')} → {end.strftime('%Y-%m-%d')}"
        rows.append(summary)

    return pd.DataFrame(rows)


def is_consistent_across_folds(fold_df: pd.DataFrame, min_positive_folds_pct: float = 50.0) -> bool:
    """Kabaca bir tutarlilik kontrolu: fold'larin en az yarisinda ortalama getiri pozitif mi?
    Tek donemlik iyi sonuca guvenmemek icin kullanilir; kesin bir garanti degildir.
    """
    if fold_df.empty:
        return False
    positive_folds = (fold_df["avg_return_pct"] > 0).sum()
    return (positive_folds / len(fold_df) * 100) >= min_positive_folds_pct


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

    result = run_backtest(ticker, df, cfg, holding_period=5, commission_pct=0.15, slippage_pct=0.10)
    print(f"\n{ticker} backtest sonucu, maliyet dahil ({len(result.trades)} islem):")
    for k, v in result.summary().items():
        print(f"  {k}: {v}")

    print("\nWalk-forward dogrulama (4 parca):")
    fold_df = walk_forward_validation(ticker, df, cfg, holding_period=5, n_splits=4,
                                       commission_pct=0.15, slippage_pct=0.10)
    print(fold_df[["fold", "period", "trade_count", "win_rate_pct", "avg_return_pct"]] if not fold_df.empty else "Yeterli veri yok")
    print(f"\nFold'lar arasi tutarli mi (>=%50 pozitif)? {is_consistent_across_folds(fold_df)}")
