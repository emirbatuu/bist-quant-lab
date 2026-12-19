import pandas as pd
import pytest

from bist_bot.paper_trading import (
    get_cash, get_closed_positions, get_open_positions, get_portfolio_summary,
    open_new_positions, record_equity_snapshot, update_open_positions,
)
from bist_bot.signal_generator import Signal

PT_CFG = {
    "starting_capital": 100000.0, "max_position_pct": 10.0,
    "max_concurrent_positions": 5, "stop_loss_atr_mult": 2.0,
    "take_profit_atr_mult": 1.0, "max_holding_days": 15,
}


def _flat_df(n=30, price=100.0, atr=2.0):
    dates = pd.bdate_range("2024-01-01", periods=n)
    return pd.DataFrame(
        {"Open": price, "High": price + 1, "Low": price - 1, "Close": price,
         "Volume": 1_000_000, "ATR_14": atr},
        index=dates,
    )


def _bullish_entry(ticker="TEST.IS", df=None):
    df = df if df is not None else _flat_df()
    signal = Signal(ticker=ticker, date=df.index[-1].strftime("%Y-%m-%d"),
                     name="İzlemeye Değer", confidence=0.8, reasons=["test"])
    return {"ticker": ticker, "df": df, "risk": None, "signals": [signal]}


class _FakeFetcher:
    def __init__(self, future_df):
        self.future_df = future_df

    def fetch(self, ticker):
        return self.future_df


def test_open_new_positions_creates_position_and_debits_cash(tmp_path):
    db_path = tmp_path / "test.db"
    entry = _bullish_entry()

    logs = open_new_positions(db_path, [entry], PT_CFG)

    assert len(logs) == 1
    open_positions = get_open_positions(db_path)
    assert len(open_positions) == 1
    assert open_positions.iloc[0]["ticker"] == "TEST.IS"
    assert get_cash(db_path) < PT_CFG["starting_capital"]


def test_open_new_positions_skips_ticker_with_no_signal(tmp_path):
    db_path = tmp_path / "test.db"
    df = _flat_df()
    entry = {"ticker": "TEST.IS", "df": df, "risk": None, "signals": []}

    logs = open_new_positions(db_path, [entry], PT_CFG)

    assert logs == []
    assert get_open_positions(db_path).empty


def test_open_new_positions_respects_max_concurrent(tmp_path):
    db_path = tmp_path / "test.db"
    cfg = dict(PT_CFG, max_concurrent_positions=1)
    entries = [_bullish_entry(ticker="A.IS"), _bullish_entry(ticker="B.IS")]

    open_new_positions(db_path, entries, cfg)

    assert len(get_open_positions(db_path)) == 1


def test_update_open_positions_closes_on_take_profit(tmp_path):
    db_path = tmp_path / "test.db"
    entry = _bullish_entry()
    open_new_positions(db_path, [entry], PT_CFG)

    future_dates = pd.bdate_range(entry["df"].index[-1] + pd.Timedelta(days=1), periods=5)
    future_df = pd.concat([
        entry["df"][["Open", "High", "Low", "Close", "Volume"]],
        pd.DataFrame({"Open": 100.0, "High": 103.0, "Low": 99.5, "Close": 102.0, "Volume": 1_000_000},
                     index=future_dates),
    ])

    logs = update_open_positions(db_path, _FakeFetcher(future_df))

    assert len(logs) == 1
    assert "take_profit" in logs[0]
    closed = get_closed_positions(db_path)
    assert len(closed) == 1
    assert closed.iloc[0]["pnl_amount"] > 0
    assert get_open_positions(db_path).empty


def test_update_open_positions_closes_on_stop_loss(tmp_path):
    db_path = tmp_path / "test.db"
    entry = _bullish_entry()
    open_new_positions(db_path, [entry], PT_CFG)

    future_dates = pd.bdate_range(entry["df"].index[-1] + pd.Timedelta(days=1), periods=5)
    future_df = pd.concat([
        entry["df"][["Open", "High", "Low", "Close", "Volume"]],
        pd.DataFrame({"Open": 100.0, "High": 100.5, "Low": 95.0, "Close": 96.0, "Volume": 1_000_000},
                     index=future_dates),
    ])

    logs = update_open_positions(db_path, _FakeFetcher(future_df))

    assert len(logs) == 1
    assert "stop_loss" in logs[0]
    closed = get_closed_positions(db_path)
    assert closed.iloc[0]["pnl_amount"] < 0


def test_portfolio_summary_reflects_starting_capital_with_no_trades(tmp_path):
    db_path = tmp_path / "test.db"
    entry = _bullish_entry()

    summary = get_portfolio_summary(db_path, [entry], PT_CFG["starting_capital"])

    assert summary.total_equity == PT_CFG["starting_capital"]
    assert summary.return_pct == 0.0
    assert summary.open_position_count == 0


def test_record_equity_snapshot_creates_log_entry(tmp_path):
    from bist_bot.paper_trading import get_equity_curve

    db_path = tmp_path / "test.db"
    entry = _bullish_entry()
    record_equity_snapshot(db_path, [entry])

    curve = get_equity_curve(db_path)
    assert len(curve) == 1
    assert curve.iloc[0]["total_equity"] == pytest.approx(0.0)  # cash not initialized yet
