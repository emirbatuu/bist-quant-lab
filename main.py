"""BIST Teknik Analiz Botu - ana calistirici.

Kullanim:
    python main.py            # gunluk rapor uretir
    python main.py --weekly   # gunluk + haftalik performans raporu uretir
"""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import pandas as pd
import yaml
from dotenv import load_dotenv

from bist_bot.data_fetcher import DataFetcher
from bist_bot.technical_analysis import analyze
from bist_bot.risk_scorer import score_ticker, filter_by_range
from bist_bot.signal_generator import generate_signals
from bist_bot.report_generator import generate_daily_report, generate_weekly_report
from bist_bot.paper_trading import run_daily_update

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def load_config(path: str = "config.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def send_telegram_message(text: str, cfg: dict) -> None:
    if not cfg.get("telegram", {}).get("enabled"):
        return
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        logger.warning("Telegram etkin ama TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID .env'de tanimli degil")
        return

    import requests
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    requests.post(url, data={"chat_id": chat_id, "text": text, "parse_mode": "Markdown"}, timeout=10)


def build_fetcher(cfg: dict) -> DataFetcher:
    return DataFetcher(
        db_path=cfg["data"]["db_path"],
        history_period=cfg["data"]["history_period"],
        interval=cfg["data"]["interval"],
        max_cache_age_hours=cfg["data"]["max_cache_age_hours"],
    )


def build_entries(cfg: dict, fetcher: DataFetcher) -> tuple[list[dict], pd.DataFrame, str]:
    """Watchlist'teki her hisse icin veri cekip analiz eder; UI ve CLI'nin ortak kullandigi cekirdek adim."""
    benchmark_ticker = cfg["benchmark"]
    benchmark_df = fetcher.fetch(benchmark_ticker)

    entries = []
    for ticker in cfg["watchlist"]:
        raw_df = fetcher.fetch(ticker)
        if raw_df.empty:
            logger.warning("%s icin veri yok, atlaniyor", ticker)
            continue

        quality = fetcher.check_quality(ticker, raw_df)
        if not quality.is_clean:
            logger.info("%s veri kalitesi notlari: eksik_gun=%d sifir_hacim=%d",
                        ticker, len(quality.missing_days), len(quality.zero_volume_days))

        analyzed_df = analyze(
            raw_df,
            volume_avg_window=cfg["signals"].get("volume_avg_window", 20),
            volume_spike_multiplier=cfg["signals"]["volume_spike_multiplier"],
        )
        risk = score_ticker(ticker, analyzed_df, benchmark_df, weights=cfg["risk"]["weights"])
        signals = generate_signals(ticker, analyzed_df, cfg["signals"])

        entries.append({"ticker": ticker, "df": analyzed_df, "risk": risk, "signals": signals})

    filtered = filter_by_range(
        [e["risk"] for e in entries], cfg["risk"]["min_score"], cfg["risk"]["max_score"]
    )
    filtered_tickers = {r.ticker for r in filtered}
    entries = [e for e in entries if e["ticker"] in filtered_tickers] or entries

    last_bench = benchmark_df.iloc[-1]
    prev_bench = benchmark_df.iloc[-2]
    bench_change = (last_bench["Close"] - prev_bench["Close"]) / prev_bench["Close"] * 100
    market_summary = (
        f"{benchmark_ticker}: {last_bench['Close']:.2f} ({bench_change:+.2f}%), "
        f"{len(entries)}/{len(cfg['watchlist'])} hisse risk araligina uygun "
        f"({cfg['risk']['min_score']}-{cfg['risk']['max_score']})"
    )
    return entries, benchmark_df, market_summary


def run(weekly: bool = False, config_path: str = "config.yaml") -> None:
    load_dotenv()
    cfg = load_config(config_path)
    fetcher = build_fetcher(cfg)

    entries, benchmark_df, market_summary = build_entries(cfg, fetcher)

    report_path = generate_daily_report(
        entries, market_summary,
        output_dir=cfg["report"]["output_dir"],
        chart_dir=cfg["report"]["chart_dir"],
        top_n=cfg["report"]["top_n"],
        db_path=cfg["data"]["db_path"],
    )
    logger.info("Gunluk rapor: %s", report_path)
    send_telegram_message(f"BIST gunluk rapor hazir: {report_path}\n\n{market_summary}", cfg)

    if cfg.get("paper_trading", {}).get("enabled"):
        pt_result = run_daily_update(
            cfg["paper_trading"]["db_path"], entries, cfg["paper_trading"], fetcher
        )
        for log in pt_result["closed"] + pt_result["opened"]:
            logger.info("[Paper Trading] %s", log)
        s = pt_result["summary"]
        logger.info(
            "[Paper Trading] Ozkaynak: %.2f TL (%+.2f%%), acik pozisyon: %d, kapanan islem: %d",
            s.total_equity, s.return_pct, s.open_position_count, s.closed_trade_count,
        )

    if weekly:
        weekly_path = generate_weekly_report(
            cfg["data"]["db_path"], fetcher, output_dir=cfg["report"]["output_dir"]
        )
        logger.info("Haftalik rapor: %s", weekly_path)
        send_telegram_message(f"BIST haftalik performans raporu hazir: {weekly_path}", cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BIST Teknik Analiz Botu")
    parser.add_argument("--weekly", action="store_true", help="Haftalik performans raporu da uret")
    parser.add_argument("--config", default="config.yaml", help="Config dosyasi yolu")
    args = parser.parse_args()

    run(weekly=args.weekly, config_path=args.config)
