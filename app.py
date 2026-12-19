"""BIST Teknik Analiz Botu icin basit yerel arayuz (Streamlit).

Calistirma:
    streamlit run app.py
"""
from __future__ import annotations

import mplfinance as mpf
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from bist_bot.backtest import is_consistent_across_folds, run_backtest, walk_forward_validation
from bist_bot.paper_trading import (
    get_closed_positions, get_equity_curve, get_open_positions,
    get_portfolio_summary, run_daily_update,
)
from bist_bot.report_generator import evaluate_signal_performance, save_signals
from main import build_entries, build_fetcher, load_config

st.set_page_config(page_title="BIST Teknik Analiz Botu", layout="wide")
load_dotenv()

SIGNAL_ICONS = {
    "İzlemeye Değer": "🟢",
    "Güçlü Trend": "🔵",
    "Tepki Potansiyeli": "🟡",
    "Zayıflama Sinyali": "🟠",
    "Kar Realizasyonu Bölgesi": "🔴",
}

# Basit ekran icin: her sinyal adini sade, jargonsuz bir "ne yapmaliyim" mesajina cevirir.
SIGNAL_PLAIN = {
    "İzlemeye Değer": {
        "action": "ALIM İÇİN İZLENEBİLİR",
        "tone": "success",
        "explanation": "Fiyat trendi yukarı dönüyor ve hacimde destek var. Erken bir yükseliş işareti olabilir.",
    },
    "Güçlü Trend": {
        "action": "GÜÇLÜ YÜKSELİŞ TRENDİNDE",
        "tone": "success",
        "explanation": "Hisse net bir yükseliş trendinde ve bu trend güçlü görünüyor.",
    },
    "Tepki Potansiyeli": {
        "action": "KISA VADELİ TEPKİ BEKLENTİSİ",
        "tone": "info",
        "explanation": "Hisse aşırı satılmış görünüyor, kısa vadeli bir toparlanma (tepki) olabilir. Daha spekülatif.",
    },
    "Zayıflama Sinyali": {
        "action": "ZAYIFLAMA — YENİ ALIMDA ACELE ETME",
        "tone": "warning",
        "explanation": "Kısa vadeli trend zayıflıyor. Elindeyse dikkatli ol, yeni alım için acele etme.",
    },
    "Kar Realizasyonu Bölgesi": {
        "action": "AŞIRI YÜKSELMİŞ — KAR REALİZASYONU DÜŞÜNÜLEBİLİR",
        "tone": "warning",
        "explanation": "Hisse kısa vadede fazla yükselmiş görünüyor. Elinde olan için kâr satışı bir seçenek olabilir.",
    },
}

_BUY_SIGNALS = {"İzlemeye Değer", "Güçlü Trend", "Tepki Potansiyeli"}


def _risk_thresholds(entries: list[dict]) -> tuple[float, float]:
    """Risk kovalarini (dusuk/orta/yuksek) sabit sayilarla degil, o gunku taranan
    hisselerin risk skoru dagilimina gore (alt/ust ucte bir) hesaplar. config.yaml'daki
    risk.min_score/max_score filtresi zaten tum hisseleri dar bir aralikta topladigi
    icin (orn. 40-80), sabit esikler (orn. <40/>70) hicbir zaman ayrisma yaratmaz."""
    scores = sorted(e["risk"].score for e in entries)
    if len(scores) < 3:
        return 40.0, 70.0
    low = scores[len(scores) // 3]
    high = scores[(2 * len(scores)) // 3]
    return low, high


def _risk_label(score: float, low: float, high: float) -> str:
    if score <= low:
        return "Düşük Risk (bugünkü tarama için görece)"
    if score <= high:
        return "Orta Risk (bugünkü tarama için görece)"
    return "Yüksek Risk (bugünkü tarama için görece)"


def _holding_period_text(cfg: dict) -> str:
    days = cfg.get("backtest", {}).get("holding_period_days", 5)
    weeks = round(days / 5, 1)
    return f"~{days} iş günü (yaklaşık {weeks} hafta)"


# Sinyalleri "en makul"den baslayarak 4 kademeye ayirir: dusuk riskli alim firsatlari
# en ustte (kucuk sermaye icin en mantikli baslangic), yuksek risk/yuksek potansiyel
# ayri bir grupta, dikkat gerektiren (satis yonlu) sinyaller her zaman en altta.
_TIERS = {
    0: ("🛡️ Güvenli Tercihler (Düşük Risk)", "Küçük sermayeyle başlamak için göreceli olarak en makul grup."),
    1: ("⚖️ Dengeli Fırsatlar (Orta Risk)", "Riski de potansiyeli de orta düzeyde."),
    2: ("🎲 Yüksek Risk / Yüksek Potansiyel", "Daha oynak hisseler — kazanç da kayıp da büyük olabilir, dikkatli boyutlandır."),
    3: ("⚠️ Dikkat Gerektirenler", "Bunlar alım sinyali değil — elindeyse temkinli olman, yeni alımda acele etmemen için."),
}


def _tier_index(entry, signal, low: float, high: float) -> int:
    if signal.name not in _BUY_SIGNALS:
        return 3
    score = entry["risk"].score
    if score <= low:
        return 0
    if score <= high:
        return 1
    return 2


@st.cache_data(show_spinner=False, ttl=3600)
def load_analysis(config_path: str, _cache_bust: int):
    cfg = load_config(config_path)
    fetcher = build_fetcher(cfg)
    entries, benchmark_df, market_summary = build_entries(cfg, fetcher)
    return cfg, entries, benchmark_df, market_summary


def render_chart(ticker: str, df: pd.DataFrame):
    plot_df = df.tail(120).copy()
    addplots = []
    for period, color in [(9, "orange"), (21, "blue"), (50, "purple")]:
        col = f"EMA_{period}"
        if col in plot_df.columns:
            addplots.append(mpf.make_addplot(plot_df[col], color=color, width=0.8))

    fig, _ = mpf.plot(
        plot_df, type="candle", style="yahoo", addplot=addplots or None,
        volume=True, title=ticker, returnfig=True,
    )
    st.pyplot(fig)


def render_today_tab(cfg, entries):
    st.subheader("🔔 Bugün İçin Öne Çıkanlar")
    st.caption(
        "Sadece bugün bir sinyal tetiklenen hisseler listelenir; en makul (düşük risk, "
        "yüksek güven) gruptan başlayarak, en riskli/spekülatif gruba doğru sıralanır. "
        "Emri sen kendi aracı kurum hesabından verirsin — bu sadece bir öneridir, garanti değildir."
    )
    st.info(st.session_state["market_summary"])

    holding_text = _holding_period_text(cfg)
    signaled = [(e, s) for e in entries for s in e["signals"]]

    if not signaled:
        st.warning(
            "Bugün izlenen hisselerde net bir sinyal tetiklenmedi. Bu normaldir — "
            "her gün fırsat çıkmaz. Yarın tekrar kontrol et."
        )
        return

    risk_low, risk_high = _risk_thresholds(entries)
    groups: dict[int, list] = {}
    for entry, signal in signaled:
        groups.setdefault(_tier_index(entry, signal, risk_low, risk_high), []).append((entry, signal))

    for tier_idx in sorted(groups):
        title, description = _TIERS[tier_idx]
        items = sorted(groups[tier_idx], key=lambda pair: pair[1].confidence, reverse=True)

        st.markdown(f"## {title}  ·  {len(items)} hisse")
        st.caption(description)

        for entry, signal in items:
            plain = SIGNAL_PLAIN.get(signal.name, {"action": signal.name, "tone": "info", "explanation": signal.rationale})
            last = entry["df"].iloc[-1]
            prev = entry["df"].iloc[-2]
            change_pct = (last["Close"] - prev["Close"]) / prev["Close"] * 100
            risk_label = _risk_label(entry["risk"].score, risk_low, risk_high)
            box = {"success": st.success, "warning": st.warning, "info": st.info}[plain["tone"]]

            with st.container(border=True):
                col1, col2 = st.columns([3, 1])
                with col1:
                    box(f"**{entry['ticker'].replace('.IS', '')}** — {plain['action']}")
                    st.write(plain["explanation"])
                    st.caption(f"Güven düzeyi: %{signal.confidence * 100:.0f} — bu bir olasılık, kesinlik değil.")
                with col2:
                    st.metric("Fiyat", f"{last['Close']:.2f} TL", delta=f"{change_pct:+.2f}%")
                    st.write(f"**Önerilen bekleme süresi:** {holding_text}")
                    st.write(f"**Risk seviyesi:** {risk_label}")

        st.markdown("")

    st.markdown("---")
    st.caption(
        "'Önerilen bekleme süresi' geçmiş verilerde test edilen ortalama vadedir, kesin "
        "bir kural değildir. Daha ayrıntılı bilgi (grafik, teknik detaylar, geçmiş test "
        "sonuçları) için 'Detaylı Görünüm' ve 'Backtest' sekmelerine bakabilirsin."
    )


def render_overview_tab(cfg, entries):
    st.subheader("Piyasa Özeti")
    st.info(st.session_state["market_summary"])

    ranked = sorted(entries, key=lambda e: e["risk"].score, reverse=True)
    top_n = st.slider("Gösterilecek hisse sayısı", 1, len(ranked), min(10, len(ranked)))
    ranked = ranked[:top_n]

    table_rows = []
    for e in ranked:
        last = e["df"].iloc[-1]
        prev = e["df"].iloc[-2]
        change_pct = (last["Close"] - prev["Close"]) / prev["Close"] * 100
        signal_names = ", ".join(f"{SIGNAL_ICONS.get(s.name, '')} {s.name}" for s in e["signals"]) or "—"
        table_rows.append({
            "Hisse": e["ticker"],
            "Fiyat": round(float(last["Close"]), 2),
            "Değişim %": round(float(change_pct), 2),
            "Risk Skoru": e["risk"].score,
            "RSI": round(float(last.get("RSI_14", float("nan"))), 1),
            "Sinyaller": signal_names,
        })

    st.subheader(f"Öne Çıkan {len(ranked)} Hisse (Risk Skoruna Göre)")
    st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

    st.subheader("Hisse Detayı")
    ticker_choice = st.selectbox("İncelemek istediğin hisseyi seç", [e["ticker"] for e in ranked])
    entry = next(e for e in ranked if e["ticker"] == ticker_choice)
    df, risk, signals = entry["df"], entry["risk"], entry["signals"]

    col1, col2 = st.columns([2, 1])
    with col1:
        render_chart(ticker_choice, df)

    with col2:
        st.metric("Risk Skoru", f"{risk.score}/100")
        st.write(f"- Volatilite: {risk.components['volatility']}")
        st.write(f"- Beta: {risk.components['beta']}")
        st.write(f"- Likidite riski: {risk.components['liquidity']}")
        st.write(f"- Drawdown: {risk.components['drawdown']}")

        st.markdown("**Sinyaller**")
        if not signals:
            st.write("Bugün için tetiklenen sinyal yok.")
        for s in signals:
            icon = SIGNAL_ICONS.get(s.name, "")
            with st.expander(f"{icon} {s.name} (güven: {s.confidence:.0%})"):
                st.write(s.rationale)

    st.subheader("Geçmiş Sinyal Performansı (Haftalık Takip)")
    fetcher = build_fetcher(cfg)
    perf = evaluate_signal_performance(cfg["data"]["db_path"], fetcher)
    if perf.empty:
        st.write("Henüz değerlendirilecek yeterli geçmiş sinyal yok. Rapor birkaç kez çalıştırıldıkça birikir.")
    else:
        st.dataframe(perf, width="stretch", hide_index=True)

    if st.button("Bugünkü sinyalleri geçmişe kaydet"):
        prices = {e["ticker"]: float(e["df"].iloc[-1]["Close"]) for e in entries}
        all_signals = [s for e in entries for s in e["signals"]]
        save_signals(cfg["data"]["db_path"], all_signals, prices)
        st.success(f"{len(all_signals)} sinyal kaydedildi.")


def render_backtest_tab(cfg, entries):
    st.subheader("Backtest ve Walk-Forward Doğrulama")
    st.caption(
        "Komisyon + kayma maliyeti dahil, gerçekçi getiri. Walk-forward: veriyi "
        "ardışık parçalara bölüp her parçada ayrı test eder — tek dönemlik 'iyi' "
        "sonuca güvenmemek için. Geçmiş performans gelecekteki sonucu garanti etmez."
    )

    tickers = [e["ticker"] for e in entries]
    ticker_choice = st.selectbox("Hisse", tickers, key="bt_ticker")
    entry = next(e for e in entries if e["ticker"] == ticker_choice)

    bt_cfg = cfg.get("backtest", {})
    col1, col2, col3 = st.columns(3)
    holding_period = col1.number_input("Elde tutma süresi (iş günü)", 1, 60, bt_cfg.get("holding_period_days", 5))
    commission_pct = col2.number_input("Komisyon (%, tek yön)", 0.0, 2.0, bt_cfg.get("commission_pct", 0.15), step=0.01)
    slippage_pct = col3.number_input("Kayma/slipaj (%, tek yön)", 0.0, 2.0, bt_cfg.get("slippage_pct", 0.10), step=0.01)
    n_splits = st.slider("Walk-forward parça sayısı", 2, 8, bt_cfg.get("walk_forward_splits", 4))

    if st.button("Backtest çalıştır", key=f"run_bt_{ticker_choice}"):
        result = run_backtest(
            ticker_choice, entry["df"], cfg["signals"], holding_period=holding_period,
            commission_pct=commission_pct, slippage_pct=slippage_pct,
        )
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("İşlem sayısı", len(result.trades))
        m2.metric("Kazanma oranı", f"%{result.win_rate_pct}")
        m3.metric("Net ort. getiri", f"%{result.avg_return_pct}", delta=f"brüt %{result.avg_gross_return_pct}")
        m4.metric("Max drawdown", f"%{result.max_drawdown_pct}")
        st.write(f"Sharpe benzeri oran: {result.sharpe_like}")

        st.markdown("**Walk-forward sonuçları (dönemsel tutarlılık)**")
        fold_df = walk_forward_validation(
            ticker_choice, entry["df"], cfg["signals"], holding_period=holding_period,
            n_splits=n_splits, commission_pct=commission_pct, slippage_pct=slippage_pct,
        )
        if fold_df.empty:
            st.write("Yeterli işlem/veri yok.")
        else:
            st.dataframe(
                fold_df[["fold", "period", "trade_count", "win_rate_pct", "avg_return_pct", "max_drawdown_pct"]],
                width="stretch", hide_index=True,
            )
            consistent = is_consistent_across_folds(fold_df)
            if consistent:
                st.success("Fold'ların en az yarısında ortalama getiri pozitif — göreceli olarak daha tutarlı.")
            else:
                st.warning(
                    "Fold'ların yarısından azında pozitif ortalama getiri var. Bu kural seti "
                    "bu hissede zaman içinde tutarlı çalışmıyor olabilir — dikkatli yorumla."
                )


def render_paper_trading_tab(cfg, entries):
    st.subheader("Sanal Portföy (Paper Trading)")
    st.caption("Gerçek para kullanılmaz. Bullish sinyallere göre otomatik sanal alım, ATR bazlı stop-loss/take-profit ile kapanır.")

    pt_cfg = cfg.get("paper_trading", {})
    if not pt_cfg.get("enabled"):
        st.warning("Paper trading config.yaml'da devre dışı (paper_trading.enabled: false).")
        return

    fetcher = build_fetcher(cfg)

    if st.button("🔄 Pozisyonları Güncelle (kontrol et + yeni sinyalleri aç)"):
        result = run_daily_update(pt_cfg["db_path"], entries, pt_cfg, fetcher)
        for log in result["closed"]:
            st.success(log)
        for log in result["opened"]:
            st.info(log)
        if not result["closed"] and not result["opened"]:
            st.write("Bugün için kapanan veya açılan pozisyon yok.")

    summary = get_portfolio_summary(pt_cfg["db_path"], entries, pt_cfg["starting_capital"])
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Toplam Özkaynak", f"{summary.total_equity:,.2f} TL", delta=f"%{summary.return_pct}")
    m2.metric("Nakit", f"{summary.cash:,.2f} TL")
    m3.metric("Gerçekleşen K/Z", f"{summary.realized_pnl:,.2f} TL")
    m4.metric("Gerçekleşmemiş K/Z", f"{summary.unrealized_pnl:,.2f} TL")

    equity_curve = get_equity_curve(pt_cfg["db_path"])
    if not equity_curve.empty:
        st.line_chart(equity_curve.set_index("date")["total_equity"])
    else:
        st.write("Henüz equity geçmişi yok — 'Pozisyonları Güncelle' birkaç gün çalıştırıldıkça birikir.")

    st.markdown(f"**Açık Pozisyonlar ({summary.open_position_count})**")
    open_positions = get_open_positions(pt_cfg["db_path"])
    if open_positions.empty:
        st.write("Açık pozisyon yok.")
    else:
        st.dataframe(
            open_positions[["ticker", "signal_name", "entry_date", "entry_price", "quantity",
                             "stop_loss_price", "take_profit_price", "max_exit_date"]],
            width="stretch", hide_index=True,
        )

    st.markdown(f"**Kapanan İşlemler ({summary.closed_trade_count})**")
    closed_positions = get_closed_positions(pt_cfg["db_path"])
    if closed_positions.empty:
        st.write("Henüz kapanan işlem yok.")
    else:
        st.dataframe(
            closed_positions[["ticker", "entry_date", "exit_date", "exit_reason", "pnl_amount", "pnl_pct"]],
            width="stretch", hide_index=True,
        )


def main():
    st.title("📈 BIST Teknik Analiz ve Risk Skorlama")
    st.caption("Kişisel kullanım amaçlı karar destek aracı — yatırım tavsiyesi değildir.")

    with st.sidebar:
        st.header("Ayarlar")
        config_path = st.text_input("Config dosyası", value="config.yaml")
        refresh = st.button("🔄 Verileri Yenile ve Analiz Et", width="stretch")
        if "cache_bust" not in st.session_state:
            st.session_state.cache_bust = 0
        if refresh:
            st.session_state.cache_bust += 1

    with st.spinner("Veriler çekiliyor ve analiz ediliyor..."):
        cfg, entries, benchmark_df, market_summary = load_analysis(
            config_path, st.session_state.get("cache_bust", 0)
        )
    st.session_state["market_summary"] = market_summary

    if not entries:
        st.warning("Watchlist için veri bulunamadı.")
        return

    tab_today, tab_overview, tab_backtest, tab_paper = st.tabs(
        ["🔔 Bugün Ne Yapmalıyım?", "Detaylı Görünüm", "Backtest", "Sanal Portföy"]
    )
    with tab_today:
        render_today_tab(cfg, entries)
    with tab_overview:
        render_overview_tab(cfg, entries)
    with tab_backtest:
        render_backtest_tab(cfg, entries)
    with tab_paper:
        render_paper_trading_tab(cfg, entries)

    st.markdown("---")
    st.caption(
        "Bu rapor yatırım tavsiyesi değildir, bilgi amaçlıdır. Sanal portföy gerçek para "
        "kullanmaz ve gelecekteki performansı garanti etmez. Yatırım kararlarınızı kendi "
        "araştırmanıza dayanarak verin."
    )


if __name__ == "__main__":
    main()
