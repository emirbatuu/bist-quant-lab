from bist_bot.backtest import is_consistent_across_folds, run_backtest, walk_forward_validation
from bist_bot.technical_analysis import analyze

CFG = {
    "rsi_period": 14, "rsi_lower": 40, "rsi_upper": 60,
    "ema_fast": 9, "ema_mid": 21, "ema_slow": 50, "ema_trend": 200,
    "volume_spike_multiplier": 1.5, "min_confidence": 0.5,
}


def test_run_backtest_returns_valid_summary(sample_ohlcv):
    analyzed = analyze(sample_ohlcv)
    result = run_backtest("TEST.IS", analyzed, CFG, holding_period=5)

    summary = result.summary()
    assert summary["ticker"] == "TEST.IS"
    assert 0 <= summary["win_rate_pct"] <= 100
    assert summary["max_drawdown_pct"] <= 0


def test_backtest_trade_returns_are_finite(sample_ohlcv):
    analyzed = analyze(sample_ohlcv)
    result = run_backtest("TEST.IS", analyzed, CFG, holding_period=5)

    for trade in result.trades:
        assert trade.return_pct == trade.return_pct  # NaN degil
        assert trade.entry_price > 0
        assert trade.exit_price > 0


def test_costs_reduce_net_return_vs_gross(sample_ohlcv):
    analyzed = analyze(sample_ohlcv)
    no_cost = run_backtest("TEST.IS", analyzed, CFG, holding_period=5, commission_pct=0.0, slippage_pct=0.0)
    with_cost = run_backtest("TEST.IS", analyzed, CFG, holding_period=5, commission_pct=0.5, slippage_pct=0.5)

    assert len(no_cost.trades) == len(with_cost.trades)
    for free_trade, paid_trade in zip(no_cost.trades, with_cost.trades):
        assert paid_trade.return_pct < free_trade.return_pct
        assert paid_trade.gross_return_pct == free_trade.gross_return_pct


def test_walk_forward_validation_splits_trades_by_period(sample_ohlcv):
    analyzed = analyze(sample_ohlcv)
    fold_df = walk_forward_validation("TEST.IS", analyzed, CFG, holding_period=5, n_splits=4)

    if not fold_df.empty:
        assert len(fold_df) == 4
        assert fold_df["trade_count"].sum() >= 0
        assert set(fold_df["fold"]) == {1, 2, 3, 4}


def test_walk_forward_validation_empty_when_no_trades():
    import pandas as pd

    empty_df = pd.DataFrame()
    result = walk_forward_validation("TEST.IS", empty_df, CFG, holding_period=5, n_splits=4)
    assert result.empty


def test_is_consistent_across_folds_handles_empty():
    import pandas as pd

    assert is_consistent_across_folds(pd.DataFrame()) is False
