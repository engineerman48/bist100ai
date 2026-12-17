import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings("ignore")

st.set_page_config(page_title="BIST 100 AI Hisse Seçici", page_icon="📈", layout="wide")

BIST100_SEKTORLER = {
    "AEFES": "İçecek & Gıda", "AGHOL": "Holding", "AKBNK": "Bankacılık", "AKCNS": "Çimento",
    "AKFGY": "GYO", "AKFYE": "Enerji", "AKSA": "Kimya & Tekstil", "AKSEN": "Enerji",
    "ALARK": "Holding & Enerji", "ALFAS": "Enerji", "ALTNY": "Savunma & Teknoloji", "ANHYT": "Sigorta",
    "ANSGR": "Sigorta", "ARCLK": "Dayanıklı Tüketim", "ARDYZ": "Yazılım & Bilişim", "ASELS": "Savunma & Teknoloji",
    "ASTOR": "Enerji & Elektrik", "AVPGY": "GYO", "BERA": "Holding", "BIMAS": "Perakende",
    "BINHO": "Holding & Teknoloji", "BRSAN": "Demir Çelik & Boru", "BRYAT": "Holding", "BSOKE": "Çimento",
    "BTCIM": "Çimento", "CANTE": "Enerji", "CCOLA": "İçecek & Gıda", "CIMSA": "Çimento",
    "CLEBI": "Havacılık & Hizmet", "CWENE": "Enerji", "DOAS": "Otomotiv", "DOHOL": "Holding",
    "ECILC": "İlaç & Sağlık", "ECZYT": "Holding", "EGEEN": "Otomotiv Yan Sanayi", "EKGYO": "GYO",
    "ENERY": "Enerji", "ENJSA": "Enerji", "ENKAI": "İnşaat & Enerji", "EREGL": "Demir Çelik",
    "EUPWR": "Enerji & Elektrik", "EUREN": "Cam & Yapı", "FROTO": "Otomotiv", "GARAN": "Bankacılık",
    "GESAN": "Enerji & Elektrik", "GOLTS": "Çimento", "GUBRF": "Kimya & Gübre", "HALKB": "Bankacılık",
    "HEKTS": "Kimya & Tarım", "ISCTR": "Bankacılık", "ISGYO": "GYO", "ISMEN": "Aracı Kurum & Finans",
    "IZENR": "Enerji", "KAYSE": "Gıda & Şeker", "KCAER": "Demir Çelik", "KCHOL": "Holding",
    "KLSER": "Seramik & Yapı", "KONTR": "Teknoloji & Enerji", "KONYA": "Çimento", "KOZAA": "Madencilik",
    "KOZAL": "Madencilik", "KRDMD": "Demir Çelik", "KTLEV": "Finans", "LMKDC": "Çimento",
    "MAVI": "Tekstil & Perakende", "MGROS": "Perakende", "MIATK": "Yazılım & Teknoloji", "MPARK": "Sağlık",
    "OBAMS": "Gıda", "ODAS": "Enerji", "OTKAR": "Otomotiv & Savunma", "OYAKC": "Çimento",
    "PASEU": "Lojistik", "PEKGY": "GYO", "PETKM": "Petrokimya", "PGSUS": "Havacılık",
    "QUAGR": "Seramik & Yapı", "REEDR": "Teknoloji", "RYGYO": "GYO", "SAHOL": "Holding",
    "SASA": "Kimya & Polyester", "SDTTR": "Savunma & Teknoloji", "SELEC": "İlaç & Sağlık", "SISE": "Cam & Kimya",
    "SKBNK": "Bankacılık", "SMRTG": "Enerji", "SOKM": "Perakende", "TABGD": "Gıda & Restoran",
    "TAVHL": "Havacılık", "TCELL": "İletişim", "THYAO": "Havacılık", "TKFEN": "Holding & İnşaat",
    "TOASO": "Otomotiv", "TSKB": "Bankacılık", "TTKOM": "İletişim", "TTRAK": "Otomotiv",
    "TUKAS": "Gıda", "TUPRS": "Enerji & Rafineri", "TURSG": "Sigorta", "ULKER": "Gıda",
    "VAKBN": "Bankacılık", "VESBE": "Dayanıklı Tüketim", "VESTL": "Dayanıklı Tüketim", "YEOTK": "Enerji & Teknoloji",
    "YKBNK": "Bankacılık", "ZOREN": "Enerji"
}

BIST100_SEMBOLLER = [f"{k}.IS" for k in BIST100_SEKTORLER.keys()]

def rsi_hesapla(seri, periyot=14):
    delta = seri.diff()
    kazanc = (delta.where(delta > 0, 0)).rolling(window=periyot).mean()
    kayip = (-delta.where(delta < 0, 0)).rolling(window=periyot).mean()
    rs = kazanc / kayip
    return 100 - (100 / (1 + rs))

def mali_tablodan_hesapla(hisse, son_fiyat):
    fk, pddd, roe, gelir_buyume, net_marj, borc_oz = np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
    try:
        hisse_adedi = getattr(hisse.fast_info, "shares", None)
        piyasa_degeri = getattr(hisse.fast_info, "market_cap", None)
        if not piyasa_degeri and hisse_adedi:
            piyasa_degeri = son_fiyat * hisse_adedi

        gelir_tablosu = hisse.income_stmt
        bilanco = hisse.balance_sheet

        net_kar = np.nan
        if gelir_tablosu is not None and not gelir_tablosu.empty:
            for kalem in ["Net Income", "Net Income Common Stockholders"]:
                if kalem in gelir_tablosu.index:
                    net_kar = gelir_tablosu.loc[kalem].dropna().iloc[0]
                    break
            if "Total Revenue" in gelir_tablosu.index:
                cirolar = gelir_tablosu.loc["Total Revenue"].dropna()
                if len(cirolar) >= 1 and cirolar.iloc[0] > 0 and pd.notnull(net_kar):
                    net_marj = net_kar / cirolar.iloc[0]
                if len(cirolar) >= 2 and cirolar.iloc[1] > 0:
                    gelir_buyume = (cirolar.iloc[0] - cirolar.iloc[1]) / cirolar.iloc[1]

        ozsermaye = np.nan
        toplam_borc = np.nan
        if bilanco is not None and not bilanco.empty:
            for kalem in ["Stockholders Equity", "Total Equity Gross Minority Interest"]:
                if kalem in bilanco.index:
                    ozsermaye = bilanco.loc[kalem].dropna().iloc[0]
                    break
            for kalem in ["Total Debt", "Long Term Debt"]:
                if kalem in bilanco.index:
                    toplam_borc = bilanco.loc[kalem].dropna().iloc[0]
                    break

        if piyasa_degeri and pd.notnull(net_kar) and net_kar > 0:
            fk = piyasa_degeri / net_kar
        if piyasa_degeri and pd.notnull(ozsermaye) and ozsermaye > 0:
            pddd = piyasa_degeri / ozsermaye
        if pd.notnull(net_kar) and pd.notnull(ozsermaye) and ozsermaye > 0:
            roe = net_kar / ozsermaye
        if pd.notnull(toplam_borc) and pd.notnull(ozsermaye) and ozsermaye > 0:
            borc_oz = (toplam_borc / ozsermaye) * 100
    except Exception:
        pass
    return fk, pddd, roe, gelir_buyume, net_marj, borc_oz
@st.cache_data(ttl=3600)
def verileri_getir(secili_semboller):
    veri_listesi = list()
    ilerleme_cubugu = st.progress(0)
    durum_metni = st.empty()
    
    toplam = len(secili_semboller)
    
    try:
        xu100 = yf.Ticker("XU100.IS").history(period="1y")
        xu100_1ay_getiri = ((xu100["Close"].iloc[-1] - xu100["Close"].iloc[-22]) / xu100["Close"].iloc[-22]) * 100 if len(xu100) > 22 else 0.0
    except Exception:
        xu100_1ay_getiri = 0.0

    for i, sembol in enumerate(secili_semboller):
        kisa_ad = sembol.replace(".IS", "")
        durum_metni.text(f"Analiz ediliyor ({i+1}/{toplam}): {kisa_ad}")
        ilerleme_cubugu.progress((i + 1) / toplam)
        
        try:
            hisse = yf.Ticker(sembol)
            gecmis = hisse.history(period="1y")
            
            if gecmis.empty or len(gecmis) < 65:
                continue

            son_fiyat = gecmis["Close"].iloc[-1]
            getiri_1ay = ((son_fiyat - gecmis["Close"].iloc[-22]) / gecmis["Close"].iloc[-22]) * 100
            getiri_3ay = ((son_fiyat - gecmis["Close"].iloc[-65]) / gecmis["Close"].iloc[-65]) * 100
            
            rsi = rsi_hesapla(gecmis["Close"]).iloc[-1]
            volatilite = gecmis["Close"].pct_change().std() * np.sqrt(252) * 100
            sma50 = gecmis["Close"].rolling(50).mean().iloc[-1]
            sma50_fark = ((son_fiyat - sma50) / sma50) * 100 if pd.notnull(sma50) and sma50 > 0 else 0.0

            try:
                bilgi = hisse.info
            except Exception:
                bilgi = dict()

            fk = bilgi.get("trailingPE", np.nan)
            pddd = bilgi.get("priceToBook", np.nan)
            roe = bilgi.get("returnOnEquity", np.nan)
            gelir_buyume = bilgi.get("revenueGrowth", np.nan)
            net_marj = bilgi.get("profitMargins", np.nan)
            borc_ozsermaye = bilgi.get("debtToEquity", np.nan)

            # Bulut sunucusunda hisse.info engellenirse mali tablolardan otomatik hesapla
            if pd.isnull(fk) or pd.isnull(pddd):
                y_fk, y_pddd, y_roe, y_gelir, y_marj, y_borc = mali_tablodan_hesapla(hisse, son_fiyat)
                if pd.isnull(fk): fk = y_fk
                if pd.isnull(pddd): pddd = y_pddd
                if pd.isnull(roe): roe = y_roe
                if pd.isnull(gelir_buyume): gelir_buyume = y_gelir
                if pd.isnull(net_marj): net_marj = y_marj
                if pd.isnull(borc_ozsermaye): borc_ozsermaye = y_borc

            sektor_adi = BIST100_SEKTORLER.get(kisa_ad, bilgi.get("sector", "Diğer"))

            veri_listesi.append({
                "Hisse": kisa_ad,
                "Sektör": sektor_adi,
                "Fiyat (TL)": round(float(son_fiyat), 2),
                "F/K": round(float(fk), 2) if pd.notnull(fk) and fk > 0 else np.nan,
                "PD/DD": round(float(pddd), 2) if pd.notnull(pddd) and pddd > 0 else np.nan,
                "ROE (%)": round(float(roe) * 100, 1) if pd.notnull(roe) else np.nan,
                "Gelir Büyümesi (%)": round(float(gelir_buyume) * 100, 1) if pd.notnull(gelir_buyume) else np.nan,
                "Net Marj (%)": round(float(net_marj) * 100, 1) if pd.notnull(net_marj) else np.nan,
                "Borç/Özsermaye": round(float(borc_ozsermaye), 1) if pd.notnull(borc_ozsermaye) else np.nan,
                "RSI (14)": round(float(rsi), 1) if pd.notnull(rsi) else 50.0,
                "SMA50 Fark (%)": round(float(sma50_fark), 1),
                "Volatilite (%)": round(float(volatilite), 1) if pd.notnull(volatilite) else 30.0,
                "1 Ay Getiri (%)": round(float(getiri_1ay), 1) if pd.notnull(getiri_1ay) else 0.0,
                "3 Ay Getiri (%)": round(float(getiri_3ay), 1) if pd.notnull(getiri_3ay) else 0.0,
                "Endeks Üstü (1 Ay)": round(float(getiri_1ay - xu100_1ay_getiri), 1) if pd.notnull(getiri_1ay) else 0.0
            })
        except Exception:
            continue

    ilerleme_cubugu.empty()
    durum_metni.empty()
    return pd.DataFrame(veri_listesi), round(float(xu100_1ay_getiri), 2)

def makine_ogrenimi_tahmini(df):
    if df.empty or len(df) < 5:
        return df, None

    model_df = df.copy()
    
    ozellikler = [
        "F/K", "PD/DD", "ROE (%)", "Gelir Büyümesi (%)", 
        "Net Marj (%)", "Borç/Özsermaye", "RSI (14)", 
        "SMA50 Fark (%)", "Volatilite (%)"
    ]

    tum_sayisal = ozellikler + ["Endeks Üstü (1 Ay)", "3 Ay Getiri (%)"]
    for col in tum_sayisal:
        model_df[col] = pd.to_numeric(model_df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        medyan_deger = model_df[col].median()
        model_df[col] = model_df[col].fillna(medyan_deger if pd.notnull(medyan_deger) else 0.0)

    scaler = StandardScaler()
    X = scaler.fit_transform(model_df[ozellikler])
    
    y = (model_df["Endeks Üstü (1 Ay)"] * 0.4) + (model_df["3 Ay Getiri (%)"] * 0.3) + (model_df["ROE (%)"] * 0.3)
    y = pd.Series(y).fillna(0.0).values

    rf_model = RandomForestRegressor(n_estimators=200, max_depth=6, random_state=42)
    rf_model.fit(X, y)

    ham_tahmin = rf_model.predict(X)
    min_t, max_t = ham_tahmin.min(), ham_tahmin.max()
    if max_t > min_t:
        df["AI Skor (0-100)"] = (((ham_tahmin - min_t) / (max_t - min_t)) * 100).round(1)
    else:
        df["AI Skor (0-100)"] = 50.0

    def karar_ver(skor):
        if skor >= 70:
            return "🚀 Güçlü Endeks Üstü Aday"
        elif skor >= 50:
            return "⚖️ Nötr / Tut"
        else:
            return "⚠️ Düşük Performans"

    df["AI Görüşü"] = df["AI Skor (0-100)"].apply(karar_ver)
    
    onem_df = pd.DataFrame({
        "Kriter": ozellikler,
        "Ağırlık (%)": (rf_model.feature_importances_ * 100).round(1)
    }).sort_values(by="Ağırlık (%)", ascending=False)

    return df.sort_values(by="AI Skor (0-100)", ascending=False).reset_index(drop=True), onem_df

st.title("🤖 BIST 100 Yapay Zeka (Machine Learning) Hisse Tarayıcı")
st.markdown("Bu uygulama, **Random Forest** makine öğrenimi algoritmasını kullanarak BIST 100 şirketlerinin temel ve teknik verilerini analiz eder ve endeks üstü getiri potansiyeli taşıyan hisseleri sıralar.")

st.sidebar.header("⚙️ Tarama Ayarları")
tarama_kapsami = st.sidebar.radio(
    "Tarama Kapsamı Seçin:",
    ("Hızlı Test (İlk 25 Hisse)", "Tüm BIST 100 (100+ Hisse - ~1.5 Dk)")
)

secilen_liste = BIST100_SEMBOLLER[:25] if "Hızlı" in tarama_kapsami else BIST100_SEMBOLLER

min_skor = st.sidebar.slider("Minimum AI Skoru Filtresi", 0, 100, 0)
sektor_filtre = st.sidebar.checkbox("Sadece 'Güçlü Endeks Üstü Aday'ları Göster", value=False)

if st.sidebar.button("🔄 Verileri Güncelle ve Analizi Başlat", type="primary"):
    st.cache_data.clear()

ham_veri, xu100_getiri = verileri_getir(secilen_liste)

if not ham_veri.empty:
    sonuc_df, onem_df = makine_ogrenimi_tahmini(ham_veri)

    gosterilecek_df = sonuc_df[sonuc_df["AI Skor (0-100)"] >= min_skor]
    if sektor_filtre:
        gosterilecek_df = gosterilecek_df[gosterilecek_df["AI Skor (0-100)"] >= 70]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Taranan Hisse Sayısı", len(sonuc_df))
    col2.metric("BIST 100 Son 1 Ay Getiri", f"%{xu100_getiri}")
    col3.metric("En Yüksek AI Skorlu Hisse", sonuc_df.iloc[0]["Hisse"], f"Skor: {sonuc_df.iloc[0]['AI Skor (0-100)']}")
    col4.metric("Güçlü Aday Sayısı", len(sonuc_df[sonuc_df["AI Skor (0-100)"] >= 70]))

    st.divider()

    sol_kolon, sag_kolon = st.columns([2.5, 1])

    with sol_kolon:
        st.subheader("📊 Yapay Zeka Hisse Sıralaması")
        st.dataframe(
            gosterilecek_df,
            use_container_width=True,
            height=550,
            column_config={
                "AI Skor (0-100)": st.column_config.ProgressColumn(
                    "AI Skor (0-100)",
                    help="Makine öğrenimi modelinin verdiği endeks üstü getiri potansiyel skoru",
                    format="%.1f",
                    min_value=0,
                    max_value=100,
                ),
            }
        )
        
        csv = gosterilecek_df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
        st.download_button(
            label="📥 Sonuçları Excel (CSV) Olarak İndir",
            data=csv,
            file_name="bist100_ai_analiz.csv",
            mime="text/csv",
        )

    with sag_kolon:
        st.subheader("🧠 Model Karar Kriterleri")
        st.caption("Random Forest modelinin puanlama yaparken hangi metriğe ne kadar ağırlık verdiğini gösterir:")
        st.bar_chart(onem_df.set_index("Kriter"))
