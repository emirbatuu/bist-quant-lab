# BIST Quant Lab — Technical Analysis, Walk-Forward Backtest & Paper Trading

[![CI](https://github.com/emirbatuu/bist-quant-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/emirbatuu/bist-quant-lab/actions/workflows/ci.yml)
![Python 3.13](https://img.shields.io/badge/python-3.13-1E3A5F)
![Pytest](https://img.shields.io/badge/pytest-35%20passing-brightgreen)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B)

> **Türkçe dokümantasyon:** [README.tr.md](./README.tr.md)
> **Disclaimer:** Decision-support & simulation tool **only** — never sends live orders and is **not investment advice**. Rule-based signals frequently underperform after fees and slippage.

A modular **Borsa İstanbul (BIST)** equity screening, risk-scoring, walk-forward backtesting, and paper-trading engine built in **Python** with **SQLite** OHLCV caching, a 3-tab **Streamlit** dashboard, and **35 offline unit & UI tests** (`pytest` + synthetic OHLCV + mocked `yfinance`).

---

## Pipeline Architecture

```mermaid
flowchart LR
    YF["yfinance (.IS tickers)"] --> FETCH["data_fetcher.py<br/>SQLite OHLCV cache &amp; QA"]
    FETCH --> TA["technical_analysis.py<br/>EMA · MACD · ADX · RSI · ATR · OBV"]
    FETCH --> RISK["risk_scorer.py<br/>0–100 (Vol · Beta vs XU100 · Liq · DD)"]
    TA --> SIG["signal_generator.py<br/>Explainable rule-based signals"]
    RISK --> SIG
    SIG --> BT["backtest.py<br/>Fees + slippage + walk-forward"]
    SIG --> PT["paper_trading.py<br/>ATR stop-loss / take-profit"]
    BT --> UI["app.py (Streamlit 3-tab UI)<br/>&amp; report_generator.py (MD + charts)"]
    PT --> UI
```

---

## Modules (`bist_bot/`)

| Module | Purpose |
| :--- | :--- |
| `data_fetcher.py` | Downloads BIST OHLCV data (`yfinance`), caches locally in SQLite, validates data quality |
| `technical_analysis.py` | EMA/MACD/ADX, RSI/StochRSI, Bollinger/ATR, OBV/VWAP/volume spikes, support/resistance |
| `risk_scorer.py` | Weighted 0–100 risk score: ATR/price volatility, beta vs `XU100.IS`, turnover liquidity, max drawdown |
| `signal_generator.py` | Explainable rule-based signals (no opaque ML) with confidence score & explicit rationale |
| `fundamentals.py` | Optional P/E, P/B, dividend yield, and sector comparison when provided by `yfinance` |
| `backtest.py` | Commission + slippage-adjusted returns and **walk-forward validation** across sequential folds |
| `paper_trading.py` | SQLite virtual portfolio with ATR-scaled stop-loss, take-profit, max holding days & equity curve |
| `report_generator.py` | Daily/weekly Markdown reports and candlestick/EMA charts (`mplfinance`) |

## Quick Start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # optional: only needed for Telegram alerts

# Run 35 offline tests (synthetic OHLCV, mocked yfinance)
pytest

# Launch 3-tab Streamlit dashboard (Overview · Backtest · Paper Portfolio)
streamlit run app.py

# CLI daily + weekly report + paper-trading update
python main.py --weekly
```

## Honest Limitations

- Rule-based signals can yield negative net returns after commission/slippage and vary sharply across walk-forward folds — surfaced transparently in the UI rather than hidden.
- Business-day validation uses a US calendar heuristic (Turkish market holidays may appear as missing days).
- Uses daily OHLC High/Low for simulated stop/target checks (ignores intraday path) and excludes taxes, dividends, and splits.
