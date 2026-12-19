"""Gunluk/haftalik rapor uretimi: markdown ozet + mum grafigi + sinyal takibi."""
from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import mplfinance as mpf
import pandas as pd

from bist_bot.risk_scorer import RiskScore
from bist_bot.signal_generator import Signal

DISCLAIMER = (
    "\n---\n"
    "*Bu rapor yatirim tavsiyesi degildir, bilgi amaclidir. "
    "Yatirim kararlarinizi kendi arastirmaniza dayanarak verin.*\n"
)

_SIGNAL_SCHEMA = """
CREATE TABLE IF NOT EXISTS signal_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker TEXT NOT NULL,
    date TEXT NOT NULL,
    name TEXT NOT NULL,
    confidence REAL NOT NULL,
    rationale TEXT,
    price_at_signal REAL,
    UNIQUE(ticker, date, name)
);
"""


def init_signal_table(db_path: str | Path) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.executescript(_SIGNAL_SCHEMA)


def save_signals(db_path: str | Path, signals: list[Signal], prices: dict[str, float]) -> None:
    init_signal_table(db_path)
    rows = [
        (s.ticker, s.date, s.name, s.confidence, s.rationale, prices.get(s.ticker))
        for s in signals
    ]
    with sqlite3.connect(db_path) as conn:
        conn.executemany(
            "INSERT OR IGNORE INTO signal_history "
            "(ticker, date, name, confidence, rationale, price_at_signal) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            rows,
        )


def load_signal_history(db_path: str | Path, since: str | None = None) -> pd.DataFrame:
    init_signal_table(db_path)
    query = "SELECT * FROM signal_history"
    params: tuple = ()
    if since:
        query += " WHERE date >= ?"
        params = (since,)
    query += " ORDER BY date"
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(query, conn, params=params)


def evaluate_signal_performance(db_path: str | Path, fetcher, forward_days: int = 5) -> pd.DataFrame:
    """Gecmis sinyallerin N is gunu sonraki getirisini hesaplar (basit hit-rate takibi)."""
    history = load_signal_history(db_path)
    if history.empty:
        return pd.DataFrame(columns=["name", "count", "win_rate_pct", "avg_return_pct"])

    results = []
    for _, row in history.iterrows():
        df = fetcher.fetch(row["ticker"])
        if df.empty:
            continue
        signal_date = pd.Timestamp(row["date"])
        future = df[df.index > signal_date]
        if len(future) < forward_days or row["price_at_signal"] in (None, 0):
            continue
        forward_price = future.iloc[forward_days - 1]["Close"]
        ret_pct = (forward_price - row["price_at_signal"]) / row["price_at_signal"] * 100
        results.append({"name": row["name"], "return_pct": ret_pct})

    if not results:
        return pd.DataFrame(columns=["name", "count", "win_rate_pct", "avg_return_pct"])

    perf_df = pd.DataFrame(results)
    is_bullish = perf_df["name"].isin(["İzlemeye Değer", "Tepki Potansiyeli", "Güçlü Trend"])
    perf_df["is_win"] = (perf_df["return_pct"] > 0) & is_bullish | \
                        (perf_df["return_pct"] < 0) & ~is_bullish

    summary = perf_df.groupby("name").agg(
        count=("return_pct", "size"),
        win_rate_pct=("is_win", lambda x: round(x.mean() * 100, 1)),
        avg_return_pct=("return_pct", lambda x: round(x.mean(), 2)),
    ).reset_index()
    return summary


def plot_chart(ticker: str, df: pd.DataFrame, chart_dir: str | Path) -> Path:
    """Mum grafigi + EMA overlay uretir, PNG olarak kaydeder."""
    chart_dir = Path(chart_dir)
    chart_dir.mkdir(parents=True, exist_ok=True)
    out_path = chart_dir / f"{ticker.replace('.', '_')}.png"

    plot_df = df.tail(120).copy()
    addplots = []
    for period, color in [(9, "orange"), (21, "blue"), (50, "purple")]:
        col = f"EMA_{period}"
        if col in plot_df.columns:
            addplots.append(mpf.make_addplot(plot_df[col], color=color, width=0.8))

    mpf.plot(
        plot_df, type="candle", style="yahoo", addplot=addplots if addplots else None,
        volume=True, title=ticker, savefig=dict(fname=out_path, dpi=120),
    )
    return out_path


def _format_signal_lines(signals: list[Signal]) -> str:
    if not signals:
        return "  - Bugun icin tetiklenen sinyal yok.\n"
    lines = []
    for s in signals:
        lines.append(f"  - **{s.name}** (guven: {s.confidence:.0%}) — {s.rationale}\n")
    return "".join(lines)


def generate_daily_report(
    entries: list[dict], market_summary: str, output_dir: str | Path,
    chart_dir: str | Path, top_n: int = 10, db_path: str | Path | None = None,
) -> Path:
    """entries: her biri {'ticker', 'df', 'risk': RiskScore, 'signals': list[Signal]} iceren liste."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    today = datetime.now().strftime("%Y-%m-%d")

    ranked = sorted(entries, key=lambda e: e["risk"].score, reverse=True)[:top_n]

    lines = [f"# BIST Gunluk Teknik/Temel Analiz Raporu — {today}\n"]
    lines.append(f"\n## Piyasa Ozeti\n\n{market_summary}\n")
    lines.append(f"\n## Öne Çıkan {len(ranked)} Hisse (Risk Skoruna Göre)\n")

    prices_for_save: dict[str, float] = {}
    all_signals: list[Signal] = []

    for entry in ranked:
        ticker = entry["ticker"]
        df = entry["df"]
        risk: RiskScore = entry["risk"]
        signals: list[Signal] = entry["signals"]
        last = df.iloc[-1]
        change_pct = (last["Close"] - df.iloc[-2]["Close"]) / df.iloc[-2]["Close"] * 100

        lines.append(f"\n### {ticker}\n")
        lines.append(f"- Fiyat: {last['Close']:.2f} TL ({change_pct:+.2f}%)\n")
        lines.append(f"- Risk skoru: {risk.score}/100 "
                      f"(volatilite={risk.components['volatility']}, "
                      f"beta={risk.components['beta']}, "
                      f"likidite_riski={risk.components['liquidity']}, "
                      f"drawdown={risk.components['drawdown']})\n")
        lines.append(f"- Teknik durum: RSI={last.get('RSI_14', float('nan')):.1f}, "
                      f"EMA9/21/50={last.get('EMA_9', float('nan')):.2f}/"
                      f"{last.get('EMA_21', float('nan')):.2f}/"
                      f"{last.get('EMA_50', float('nan')):.2f}\n")
        lines.append("- Sinyaller:\n")
        lines.append(_format_signal_lines(signals))

        chart_path = plot_chart(ticker, df, chart_dir)
        lines.append(f"- Grafik: `{chart_path}`\n")

        prices_for_save[ticker] = float(last["Close"])
        all_signals.extend(signals)

    if db_path is not None and all_signals:
        save_signals(db_path, all_signals, prices_for_save)

    lines.append(DISCLAIMER)
    report_path = output_dir / f"gunluk_rapor_{today}.md"
    report_path.write_text("".join(lines), encoding="utf-8")
    return report_path


def generate_weekly_report(db_path: str | Path, fetcher, output_dir: str | Path,
                            forward_days: int = 5) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    today = datetime.now().strftime("%Y-%m-%d")

    perf = evaluate_signal_performance(db_path, fetcher, forward_days=forward_days)

    lines = [f"# BIST Haftalik Sinyal Performans Raporu — {today}\n"]
    lines.append(f"\nDegerlendirme penceresi: sinyal sonrasi {forward_days} is gunu\n\n")
    if perf.empty:
        lines.append("Henuz degerlendirilecek yeterli gecmis sinyal yok.\n")
    else:
        lines.append("| Sinyal | Adet | Basari Orani (%) | Ort. Getiri (%) |\n")
        lines.append("|---|---|---|---|\n")
        for _, row in perf.iterrows():
            lines.append(f"| {row['name']} | {row['count']} | {row['win_rate_pct']} | {row['avg_return_pct']} |\n")

    lines.append(DISCLAIMER)
    report_path = output_dir / f"haftalik_rapor_{today}.md"
    report_path.write_text("".join(lines), encoding="utf-8")
    return report_path


if __name__ == "__main__":
    from bist_bot.data_fetcher import DataFetcher
    from bist_bot.technical_analysis import analyze
    from bist_bot.risk_scorer import score_ticker
    from bist_bot.signal_generator import generate_signals

    cfg = {
        "rsi_period": 14, "rsi_lower": 40, "rsi_upper": 60,
        "ema_fast": 9, "ema_mid": 21, "ema_slow": 50, "ema_trend": 200,
        "volume_spike_multiplier": 1.5, "min_confidence": 0.5,
    }

    fetcher = DataFetcher(db_path="data/bist_data.db")
    benchmark_df = fetcher.fetch("XU100.IS")
    tickers = ["THYAO.IS", "GARAN.IS", "ASELS.IS"]

    entries = []
    for ticker in tickers:
        raw = fetcher.fetch(ticker)
        analyzed = analyze(raw)
        risk = score_ticker(ticker, analyzed, benchmark_df)
        signals = generate_signals(ticker, analyzed, cfg)
        entries.append({"ticker": ticker, "df": analyzed, "risk": risk, "signals": signals})

    last_bench = benchmark_df.iloc[-1]
    prev_bench = benchmark_df.iloc[-2]
    bench_change = (last_bench["Close"] - prev_bench["Close"]) / prev_bench["Close"] * 100
    market_summary = f"BIST100 (XU100): {last_bench['Close']:.2f} ({bench_change:+.2f}%)"

    report_path = generate_daily_report(
        entries, market_summary, output_dir="reports", chart_dir="charts",
        top_n=10, db_path="data/bist_data.db",
    )
    print(f"\nGunluk rapor olusturuldu: {report_path}")

    weekly_path = generate_weekly_report("data/bist_data.db", fetcher, output_dir="reports")
    print(f"Haftalik rapor olusturuldu: {weekly_path}")
