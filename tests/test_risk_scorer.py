from bist_bot.risk_scorer import (
    compute_atr_volatility, compute_beta, compute_max_drawdown,
    compute_liquidity_turnover, score_ticker, filter_by_range, RiskScore,
)
from bist_bot.technical_analysis import analyze


def test_compute_atr_volatility(sample_ohlcv):
    analyzed = analyze(sample_ohlcv)
    vol = compute_atr_volatility(analyzed)
    assert vol > 0


def test_compute_beta_reasonable_range(sample_ohlcv, sample_benchmark_ohlcv):
    beta = compute_beta(sample_ohlcv, sample_benchmark_ohlcv)
    assert beta is None or -5 < beta < 5


def test_compute_max_drawdown_is_non_positive(sample_ohlcv):
    dd = compute_max_drawdown(sample_ohlcv)
    assert dd <= 0


def test_compute_liquidity_turnover_none_without_market_cap(sample_ohlcv):
    assert compute_liquidity_turnover(sample_ohlcv, market_cap=None) is None


def test_compute_liquidity_turnover_with_market_cap(sample_ohlcv):
    turnover = compute_liquidity_turnover(sample_ohlcv, market_cap=1_000_000_000)
    assert turnover is not None and turnover > 0


def test_score_ticker_in_0_100_range(sample_ohlcv, sample_benchmark_ohlcv):
    analyzed = analyze(sample_ohlcv)
    result = score_ticker("TEST.IS", analyzed, sample_benchmark_ohlcv, market_cap=5_000_000_000)
    assert 0 <= result.score <= 100


def test_filter_by_range():
    scores = [
        RiskScore("A", 30, None, None, None, 0, {}),
        RiskScore("B", 55, None, None, None, 0, {}),
        RiskScore("C", 90, None, None, None, 0, {}),
    ]
    filtered = filter_by_range(scores, 40, 80)
    assert [s.ticker for s in filtered] == ["B"]
