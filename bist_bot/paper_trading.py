"""Sanal (paper trading) portfoy motoru.

GERCEK PARA KULLANMAZ. Sadece bugunku bullish sinyaller uzerinden, ATR bazli
stop-loss/take-profit kurallariyla sanal pozisyon acip kapatarak stratejinin
gercek zamanda nasil performans gosterdigini, gercek parayla denemeden takip
etmeyi saglar. Kisa pozisyon (short) desteklenmez - sadece "al" sinyalleri
degerlendirilir, cunku hedef kullanim kucuk sermayeli, spot alim-satim yapan
bireysel yatirimcidir.

Pozisyon buyuklugu: toplam sanal ozkaynagin (equity) sabit bir yuzdesi
(max_position_pct). Ayni anda acik pozisyon sayisi max_concurrent_positions
ile sinirlidir - boylece tum sermaye tek hisseye bagli kalmaz.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

from bist_bot.signal_generator import Signal

_BULLISH_SIGNALS = {"İzlemeye Değer", "Tepki Potansiyeli", "Güçlü Trend"}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS paper_positions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker TEXT NOT NULL,
    signal_name TEXT,
    entry_date TEXT NOT NULL,
    entry_price REAL NOT NULL,
    quantity REAL NOT NULL,
    stop_loss_price REAL,
    take_profit_price REAL,
    max_exit_date TEXT,
    status TEXT NOT NULL DEFAULT 'open',
    exit_date TEXT,
    exit_price REAL,
    exit_reason TEXT,
    pnl_amount REAL,
    pnl_pct REAL
);

CREATE TABLE IF NOT EXISTS paper_cash (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    cash REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS paper_equity_log (
    date TEXT PRIMARY KEY,
    cash REAL,
    positions_value REAL,
    total_equity REAL
);
"""


@dataclass
class PortfolioSummary:
    starting_capital: float
    cash: float
    positions_value: float
    total_equity: float
    realized_pnl: float
    unrealized_pnl: float
    return_pct: float
    open_position_count: int
    closed_trade_count: int


def _init_db(db_path: str | Path) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.executescript(_SCHEMA)


def _ensure_cash_initialized(db_path: str | Path, starting_capital: float) -> None:
    _init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        row = conn.execute("SELECT cash FROM paper_cash WHERE id = 1").fetchone()
        if row is None:
            conn.execute("INSERT INTO paper_cash (id, cash) VALUES (1, ?)", (starting_capital,))


def get_cash(db_path: str | Path) -> float:
    with sqlite3.connect(db_path) as conn:
        row = conn.execute("SELECT cash FROM paper_cash WHERE id = 1").fetchone()
    return float(row[0]) if row else 0.0


def _set_cash(db_path: str | Path, value: float) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute("UPDATE paper_cash SET cash = ? WHERE id = 1", (value,))


def get_open_positions(db_path: str | Path) -> pd.DataFrame:
    _init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(
            "SELECT * FROM paper_positions WHERE status = 'open' ORDER BY entry_date", conn
        )


def get_closed_positions(db_path: str | Path) -> pd.DataFrame:
    _init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(
            "SELECT * FROM paper_positions WHERE status = 'closed' ORDER BY exit_date", conn
        )


def _open_position(db_path: str | Path, ticker: str, signal_name: str, entry_date: str,
                    entry_price: float, quantity: float, stop_loss_price: float,
                    take_profit_price: float, max_exit_date: str) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT INTO paper_positions "
            "(ticker, signal_name, entry_date, entry_price, quantity, stop_loss_price, "
            "take_profit_price, max_exit_date, status) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'open')",
            (ticker, signal_name, entry_date, entry_price, quantity,
             stop_loss_price, take_profit_price, max_exit_date),
        )


def _close_position(db_path: str | Path, position_id: int, exit_date: str,
                     exit_price: float, exit_reason: str, entry_price: float, quantity: float) -> None:
    pnl_amount = (exit_price - entry_price) * quantity
    pnl_pct = (exit_price - entry_price) / entry_price * 100
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE paper_positions SET status='closed', exit_date=?, exit_price=?, "
            "exit_reason=?, pnl_amount=?, pnl_pct=? WHERE id=?",
            (exit_date, exit_price, exit_reason, pnl_amount, pnl_pct, position_id),
        )


def _check_exit_conditions(position: pd.Series, price_history: pd.DataFrame) -> tuple | None:
    """entry_date sonrasi gunleri kronolojik tarar; stop-loss/take-profit/max-sure
    tetiklenirse (exit_date, exit_price, exit_reason) dondurur, yoksa None."""
    future = price_history[price_history.index > pd.Timestamp(position["entry_date"])]
    max_exit = pd.Timestamp(position["max_exit_date"]) if position["max_exit_date"] else None

    for date, row in future.iterrows():
        if row["Low"] <= position["stop_loss_price"]:
            return date.strftime("%Y-%m-%d"), float(position["stop_loss_price"]), "stop_loss"
        if row["High"] >= position["take_profit_price"]:
            return date.strftime("%Y-%m-%d"), float(position["take_profit_price"]), "take_profit"
        if max_exit is not None and date >= max_exit:
            return date.strftime("%Y-%m-%d"), float(row["Close"]), "max_holding"

    return None


def update_open_positions(db_path: str | Path, fetcher) -> list[str]:
    """Acik pozisyonlarin stop-loss/take-profit/max-sure kosullarini kontrol eder,
    tetiklenenleri kapatir. Kapanan islemler icin log mesajlari dondurur."""
    _init_db(db_path)
    logs = []
    open_positions = get_open_positions(db_path)

    for _, position in open_positions.iterrows():
        df = fetcher.fetch(position["ticker"])
        if df.empty:
            continue

        exit_info = _check_exit_conditions(position, df)
        if exit_info is None:
            continue

        exit_date, exit_price, exit_reason = exit_info
        _close_position(
            db_path, int(position["id"]), exit_date, exit_price, exit_reason,
            float(position["entry_price"]), float(position["quantity"]),
        )
        proceeds = exit_price * position["quantity"]
        _set_cash(db_path, get_cash(db_path) + proceeds)
        logs.append(
            f"{position['ticker']}: pozisyon kapandi ({exit_reason}) @ {exit_price:.2f}, "
            f"getiri %{(exit_price - position['entry_price']) / position['entry_price'] * 100:.2f}"
        )

    return logs


def _compute_positions_value(db_path: str | Path, price_map: dict[str, float]) -> float:
    open_positions = get_open_positions(db_path)
    total = 0.0
    for _, row in open_positions.iterrows():
        price = price_map.get(row["ticker"], row["entry_price"])
        total += row["quantity"] * price
    return total


def open_new_positions(db_path: str | Path, entries: list[dict], cfg: dict) -> list[str]:
    """entries: main.build_entries()'in dondurdugu liste (ticker, df, risk, signals).
    Bugun bullish sinyali olan, halihazirda acik pozisyonu olmayan hisseler icin
    ATR bazli stop/hedef ile sanal pozisyon acar. cfg: config.yaml['paper_trading']."""
    _ensure_cash_initialized(db_path, cfg["starting_capital"])
    logs = []

    open_positions = get_open_positions(db_path)
    open_tickers = set(open_positions["ticker"]) if not open_positions.empty else set()
    slots_available = cfg["max_concurrent_positions"] - len(open_positions)
    if slots_available <= 0:
        return logs

    price_map = {e["ticker"]: float(e["df"].iloc[-1]["Close"]) for e in entries}
    cash = get_cash(db_path)
    total_equity = cash + _compute_positions_value(db_path, price_map)

    for entry in entries:
        if slots_available <= 0:
            break

        ticker = entry["ticker"]
        if ticker in open_tickers:
            continue

        bullish_signals = [s for s in entry["signals"] if s.name in _BULLISH_SIGNALS]
        if not bullish_signals:
            continue

        last = entry["df"].iloc[-1]
        atr = last.get("ATR_14")
        if atr is None or pd.isna(atr) or atr <= 0:
            continue

        entry_price = float(last["Close"])
        target_value = min(total_equity * cfg["max_position_pct"] / 100, cash)
        quantity = int(target_value // entry_price)
        if quantity < 1:
            continue

        cost = quantity * entry_price
        stop_loss_price = entry_price - atr * cfg["stop_loss_atr_mult"]
        take_profit_price = entry_price + atr * cfg["take_profit_atr_mult"]
        max_exit_date = (
            pd.Timestamp(last.name) + pd.tseries.offsets.BDay(cfg["max_holding_days"])
        ).strftime("%Y-%m-%d")

        _open_position(
            db_path, ticker, bullish_signals[0].name, last.name.strftime("%Y-%m-%d"),
            entry_price, quantity, stop_loss_price, take_profit_price, max_exit_date,
        )

        cash -= cost
        _set_cash(db_path, cash)
        open_tickers.add(ticker)
        slots_available -= 1
        logs.append(
            f"{ticker}: yeni sanal pozisyon acildi @ {entry_price:.2f} x{quantity} adet "
            f"(stop={stop_loss_price:.2f}, hedef={take_profit_price:.2f})"
        )

    return logs


def record_equity_snapshot(db_path: str | Path, entries: list[dict]) -> None:
    _init_db(db_path)
    price_map = {e["ticker"]: float(e["df"].iloc[-1]["Close"]) for e in entries}
    cash = get_cash(db_path)
    positions_value = _compute_positions_value(db_path, price_map)
    today = datetime.now().strftime("%Y-%m-%d")

    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO paper_equity_log (date, cash, positions_value, total_equity) "
            "VALUES (?, ?, ?, ?)",
            (today, cash, positions_value, cash + positions_value),
        )


def get_equity_curve(db_path: str | Path) -> pd.DataFrame:
    _init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(
            "SELECT * FROM paper_equity_log ORDER BY date", conn, parse_dates=["date"]
        )


def get_portfolio_summary(db_path: str | Path, entries: list[dict], starting_capital: float) -> PortfolioSummary:
    _ensure_cash_initialized(db_path, starting_capital)
    price_map = {e["ticker"]: float(e["df"].iloc[-1]["Close"]) for e in entries}

    cash = get_cash(db_path)
    open_positions = get_open_positions(db_path)
    closed_positions = get_closed_positions(db_path)

    positions_value = _compute_positions_value(db_path, price_map)
    unrealized_pnl = sum(
        (price_map.get(row["ticker"], row["entry_price"]) - row["entry_price"]) * row["quantity"]
        for _, row in open_positions.iterrows()
    )
    realized_pnl = float(closed_positions["pnl_amount"].sum()) if not closed_positions.empty else 0.0
    total_equity = cash + positions_value

    return PortfolioSummary(
        starting_capital=starting_capital,
        cash=round(cash, 2),
        positions_value=round(positions_value, 2),
        total_equity=round(total_equity, 2),
        realized_pnl=round(realized_pnl, 2),
        unrealized_pnl=round(unrealized_pnl, 2),
        return_pct=round((total_equity - starting_capital) / starting_capital * 100, 2),
        open_position_count=len(open_positions),
        closed_trade_count=len(closed_positions),
    )


def run_daily_update(db_path: str | Path, entries: list[dict], cfg: dict, fetcher) -> dict:
    """Gunluk calistirmada cagrilacak tek giris noktasi: once acik pozisyonlari
    kontrol et/kapat, sonra yeni sinyallere gore pozisyon ac, sonra equity kaydet."""
    _ensure_cash_initialized(db_path, cfg["starting_capital"])

    close_logs = update_open_positions(db_path, fetcher)
    open_logs = open_new_positions(db_path, entries, cfg)
    record_equity_snapshot(db_path, entries)
    summary = get_portfolio_summary(db_path, entries, cfg["starting_capital"])

    return {"summary": summary, "closed": close_logs, "opened": open_logs}


if __name__ == "__main__":
    from bist_bot.data_fetcher import DataFetcher
    from bist_bot.technical_analysis import analyze
    from bist_bot.risk_scorer import score_ticker
    from bist_bot.signal_generator import generate_signals

    signal_cfg = {
        "rsi_period": 14, "rsi_lower": 40, "rsi_upper": 60,
        "ema_fast": 9, "ema_mid": 21, "ema_slow": 50, "ema_trend": 200,
        "volume_spike_multiplier": 1.5, "min_confidence": 0.5,
    }
    paper_cfg = {
        "starting_capital": 100000.0, "max_position_pct": 10.0,
        "max_concurrent_positions": 5, "stop_loss_atr_mult": 2.0,
        "take_profit_atr_mult": 3.0, "max_holding_days": 15,
    }

    fetcher = DataFetcher(db_path="data/bist_data.db")
    benchmark_df = fetcher.fetch("XU100.IS")
    tickers = ["THYAO.IS", "GARAN.IS", "ASELS.IS"]

    entries = []
    for ticker in tickers:
        analyzed = analyze(fetcher.fetch(ticker))
        risk = score_ticker(ticker, analyzed, benchmark_df)
        signals = generate_signals(ticker, analyzed, signal_cfg)
        entries.append({"ticker": ticker, "df": analyzed, "risk": risk, "signals": signals})

    result = run_daily_update("data/bist_data.db", entries, paper_cfg, fetcher)
    print("\nKapanan pozisyonlar:")
    for log in result["closed"]:
        print(f"  {log}")
    print("\nAcilan pozisyonlar:")
    for log in result["opened"]:
        print(f"  {log}")

    s = result["summary"]
    print(f"\nSanal portfoy ozeti:")
    print(f"  Baslangic sermayesi: {s.starting_capital:.2f} TL")
    print(f"  Nakit: {s.cash:.2f} TL, Pozisyon degeri: {s.positions_value:.2f} TL")
    print(f"  Toplam ozkaynak: {s.total_equity:.2f} TL ({s.return_pct:+.2f}%)")
    print(f"  Gerceklesen K/Z: {s.realized_pnl:.2f} TL, Gerceklesmemis K/Z: {s.unrealized_pnl:.2f} TL")
    print(f"  Acik pozisyon: {s.open_position_count}, Kapanan islem: {s.closed_trade_count}")
