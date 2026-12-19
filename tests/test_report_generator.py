from bist_bot.report_generator import (
    save_signals, load_signal_history, generate_daily_report, DISCLAIMER,
)
from bist_bot.signal_generator import Signal
from bist_bot.risk_scorer import score_ticker
from bist_bot.technical_analysis import analyze


def test_save_and_load_signal_history(tmp_path):
    db_path = tmp_path / "test.db"
    signals = [Signal(ticker="TEST.IS", date="2024-01-01", name="İzlemeye Değer",
                       confidence=0.8, reasons=["test gerekce"])]

    save_signals(db_path, signals, {"TEST.IS": 100.0})
    history = load_signal_history(db_path)

    assert len(history) == 1
    assert history.iloc[0]["ticker"] == "TEST.IS"
    assert history.iloc[0]["price_at_signal"] == 100.0


def test_save_signals_is_idempotent(tmp_path):
    db_path = tmp_path / "test.db"
    signals = [Signal(ticker="TEST.IS", date="2024-01-01", name="İzlemeye Değer",
                       confidence=0.8, reasons=["test"])]

    save_signals(db_path, signals, {"TEST.IS": 100.0})
    save_signals(db_path, signals, {"TEST.IS": 100.0})

    history = load_signal_history(db_path)
    assert len(history) == 1


def test_generate_daily_report_includes_disclaimer(tmp_path, sample_ohlcv, sample_benchmark_ohlcv, monkeypatch):
    import bist_bot.report_generator as rg
    monkeypatch.setattr(rg, "plot_chart", lambda ticker, df, chart_dir: tmp_path / "fake.png")

    analyzed = analyze(sample_ohlcv)
    risk = score_ticker("TEST.IS", analyzed, sample_benchmark_ohlcv, market_cap=1_000_000_000)
    entries = [{"ticker": "TEST.IS", "df": analyzed, "risk": risk, "signals": []}]

    report_path = generate_daily_report(
        entries, market_summary="test piyasa ozeti",
        output_dir=tmp_path / "reports", chart_dir=tmp_path / "charts",
        top_n=10, db_path=tmp_path / "test.db",
    )

    content = report_path.read_text(encoding="utf-8")
    assert "yatirim tavsiyesi degildir" in content
    assert "TEST.IS" in content
