# BIST Teknik Analiz ve Raporlama Botu

Borsa İstanbul hisseleri için kişisel kullanım amaçlı, orta-yüksek risk toleransına
uygun fırsatları tarayan; teknik + temel analiz yapan; günlük/haftalık rapor üreten
bir Python botu. Ayrıca gerçek para kullanmadan stratejiyi canlı takip edebileceğin
bir sanal portföy (paper trading) ve maliyet dahil / walk-forward backtest içerir.

> **Bu bir yatırım tavsiyesi aracı değildir, karar destek aracıdır — ve asla
> gerçek emir göndermez.** Hiçbir kural seti kâr garantisi vermez; geçmiş
> performans gelecekteki sonucu göstermez. Emri her zaman sen, kendi aracı kurum
> hesabından, kendi kararınla verirsin. Her rapor bu uyarıyla biter.

## Kurulum

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # Telegram kullanacaksan token/chat_id'yi doldur
```

## Kullanım

### Komut satırı
```bash
python main.py            # gunluk rapor + paper trading guncellemesi
python main.py --weekly   # + haftalik performans raporu
python main.py --config config.yaml
```

### Yerel arayüz (Streamlit)
```bash
streamlit run app.py
```
Tarayıcıda `http://localhost:8501` açılır. Üç sekme:
- **Genel Bakış** — risk skoruna göre sıralı hisseler, sinyaller, hisse detayı, geçmiş sinyal performansı
- **Backtest** — komisyon/kayma dahil gerçekçi getiri + walk-forward doğrulama (parametreleri arayüzden değiştirebilirsin)
- **Sanal Portföy** — paper trading: özkaynak, equity eğrisi, açık/kapanan pozisyonlar

Çıktılar:
- `reports/gunluk_rapor_YYYY-MM-DD.md` — öne çıkan hisseler, risk skorları, sinyaller
- `reports/haftalik_rapor_YYYY-MM-DD.md` — geçmiş sinyallerin başarı oranı/getirisi
- `charts/*.png` — her öne çıkan hisse için mum grafiği + EMA overlay
- `data/bist_data.db` — OHLCV cache, sinyal geçmişi, sanal portföy pozisyonları (hepsi tek SQLite dosyasında)

## Konfigürasyon (`config.yaml`)

- `watchlist`: izlenecek BIST hisseleri (yfinance formatı, `.IS` suffix'i ile)
- `benchmark`: beta hesaplaması için kullanılan endeks (varsayılan `XU100.IS`)
- `risk.min_score` / `risk.max_score`: filtrelenecek risk skoru aralığı (0-100, orta-yüksek risk için varsayılan 40-80)
- `risk.weights`: risk skoru bileşen ağırlıkları (volatilite, beta, likidite, drawdown)
- `signals`: EMA periyotları, RSI bandı, hacim spike çarpanı, minimum sinyal güveni
- `backtest`: elde tutma süresi, komisyon/kayma yüzdeleri (temsili değerler — **kendi aracı kurumunun gerçek oranlarını gir**), walk-forward parça sayısı
- `paper_trading`: sanal başlangıç sermayesi, maksimum pozisyon/hisse yüzdesi, eşzamanlı pozisyon limiti, ATR bazlı stop-loss/take-profit çarpanları, maksimum elde tutma günü
- `telegram.enabled`: `true` yaparsan `.env`'deki `TELEGRAM_BOT_TOKEN`/`TELEGRAM_CHAT_ID` kullanılır

## Modüller (`bist_bot/`)

| Modül | Görev |
|---|---|
| `data_fetcher.py` | yfinance'den OHLCV çeker, SQLite'a cache'ler, veri kalitesi kontrolü yapar |
| `technical_analysis.py` | EMA/MACD/ADX, RSI/StochRSI, Bollinger/ATR, OBV/VWAP/hacim spike, destek-direnç |
| `risk_scorer.py` | 0-100 risk skoru: volatilite (ATR/fiyat), beta, likidite (devir hızı), max drawdown |
| `signal_generator.py` | Kural bazlı, açıklanabilir sinyaller (ML yok) — her sinyalde güven skoru + gerekçe |
| `fundamentals.py` | F/K, PD/DD, temettü verimi (opsiyonel, yfinance'de mevcutsa), sektör karşılaştırma |
| `report_generator.py` | Markdown günlük/haftalık rapor, mum grafiği, sinyal geçmişi takibi |
| `backtest.py` | Komisyon+kayma dahil gerçekçi getiri; walk-forward doğrulama (verinin ardışık parçalarında ayrı test) |
| `paper_trading.py` | Sanal portföy motoru: ATR bazlı stop-loss/take-profit ile sinyal üzerinden sanal alım, equity takibi |

Her modülün sonunda `python -m bist_bot.<modul_adi>` ile çalıştırılabilen bir
uçtan uca örnek (`if __name__ == "__main__"`) bulunur.

## Paper Trading Nasıl Çalışır

1. Watchlist'teki bir hissede bugün "al" tipi bir sinyal (İzlemeye Değer, Tepki
   Potansiyeli, Güçlü Trend) tetiklenirse ve o hissede zaten açık sanal pozisyon
   yoksa, sanal özkaynağın `max_position_pct`'i kadar (nakit sınırına kadar) sanal
   pozisyon açılır.
2. Stop-loss = giriş fiyatı − ATR × `stop_loss_atr_mult`; take-profit = giriş
   fiyatı + ATR × `take_profit_atr_mult`. ATR volatiliteye göre otomatik ölçeklenir.
3. Her çalıştırmada açık pozisyonlar kontrol edilir: o günün Low'u stop-loss'a
   değdiyse veya High'ı take-profit'e ulaştıysa, ya da `max_holding_days` dolduysa
   pozisyon kapanır ve nakde döner.
4. Kısa pozisyon (short) desteklenmez — hedef kullanım küçük sermayeli, sadece
   alım yapan bireysel yatırımcı senaryosudur.
5. **Gerçek para hiçbir zaman hareket etmez.** Bu tamamen SQLite içinde tutulan bir
   simülasyondur; gerçek alım/satımı sen kendi aracı kurum uygulamandan yaparsın.

Amaç: gerçek parayla denemeden önce, stratejinin gerçek zamanlı, gerçek fiyatlarla
nasıl davrandığını haftalarca/aylarca gözlemleyebilmen. Birkaç haftalık pozitif
sonuç bile gelecekte kazanç garantisi değildir — bakılması gereken şey tutarlılık
(bkz. backtest'teki walk-forward sekmesi) ve senin risk toleransın.

## Test

```bash
python -m pytest tests/ -v
```

35 test, sentetik OHLCV verisi kullanır (gerçek ağ çağrısı yapmaz), `data_fetcher`
testleri `yf.download` çağrısını mock'lar. Streamlit arayüzü ayrıca
`streamlit.testing.v1.AppTest` ile uçtan uca (script çalıştırma + buton
tıklamaları) doğrulanmıştır.

## Bilinen Sınırlamalar ve Riskler

- **Bu bot kâr vaat etmez.** `backtest` sekmesinde göreceğin gibi, kural bazlı
  sinyaller bazı hisselerde/dönemlerde maliyet sonrası net negatif ve fold'lar
  arası tutarsız çıkabiliyor — bu beklenen ve dürüst bir sonuçtur, gizlenmemiştir.
- Veri kalitesi kontrolü iş günü takvimini ABD borsa takvimine göre karşılaştırır;
  Türkiye'ye özgü resmi tatiller "eksik gün" olarak görünebilir (false positive).
- Piyasa değeri / temel veriler yfinance'in BIST hisseleri için sağladığı bilgiye
  bağlıdır; bazı alanlar (özellikle küçük/orta ölçekli hisselerde) eksik olabilir —
  bu durumda risk skoru ilgili bileşen için nötr (50) değer kullanır.
- Backtest ve paper trading basitleştirilmiş varsayımlar kullanır: günlük Low/High
  ile stop/hedef kontrolü (gün içi tam fiyat hareketini bilmiyoruz), sabit
  komisyon/kayma yüzdesi (gerçek değerler aracı kurumuna göre değişir), örtüşen
  işlemler tam olarak birbirini etkilemez varsayılır. Gerçek sonuçlar farklı olur.
- Sanal portföy TL bazlı ve tek para birimlidir; vergi (stopaj vb.), temettü,
  bölünme/sermaye artırımı gibi kurumsal olaylar hesaba katılmaz.
- Bu proje bir yatırım danışmanı değildir ve yerini tutmaz; lisanslı bir finansal
  danışmana danışmadan yatırım kararı vermek tamamen kullanıcının sorumluluğundadır.
