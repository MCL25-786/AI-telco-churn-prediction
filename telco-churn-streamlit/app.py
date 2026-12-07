"""Aplikasi Streamlit: Prediksi Customer Churn Telco.

Jalankan secara lokal:  streamlit run app.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay,
                             RocCurveDisplay)

import model_utils as mu

st.set_page_config(page_title="Prediksi Churn Telco", page_icon="📡", layout="wide")
RED, GREEN, BLUE = "#D1495B", "#4C9F70", "#3D5A80"
NAVY, INK, SOFT = "#1B2A49", "#1F2A44", "#F5F7FB"

# ------------------------------------------------------------------ tampilan (hanya gaya, bukan isi)
sns.set_theme(style="whitegrid", rc={
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": "#CBD3E1", "grid.color": "#E6EAF2", "grid.linestyle": "-",
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": "#4A5675", "ytick.color": "#4A5675",
    "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.family": "sans-serif", "figure.dpi": 110,
})

CUSTOM_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], [data-testid="stAppViewContainer"] {{ font-family: 'Inter', sans-serif; }}

/* latar halaman */
[data-testid="stAppViewContainer"] {{
    background: radial-gradient(1200px 500px at 85% -10%, #FCE6EA 0%, rgba(252,230,234,0) 60%),
                radial-gradient(900px 500px at -10% 0%, #E1E9F7 0%, rgba(225,233,247,0) 60%),
                {SOFT};
}}
[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1250px; }}

/* judul */
h1 {{
    font-weight: 800 !important; letter-spacing: -0.5px; color: {NAVY} !important;
    padding-bottom: .55rem; margin-bottom: 1rem !important;
    background: linear-gradient({RED}, {RED}) left bottom / 90px 4px no-repeat;
}}
h2, h3 {{ color: {NAVY} !important; font-weight: 700 !important; letter-spacing: -0.2px; }}
h3 {{ border-left: 4px solid {RED}; padding-left: .6rem; margin-top: 1.4rem !important; }}

/* sidebar */
[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, {NAVY} 0%, #2B4170 55%, {BLUE} 100%);
    border-right: none;
}}
[data-testid="stSidebar"] * {{ color: #F2F5FB !important; }}
[data-testid="stSidebar"] h1 {{
    background: none; font-size: 1.45rem; padding-bottom: 0; color: #FFFFFF !important;
}}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {{ color: #AFC0E0 !important; }}
[data-testid="stSidebar"] hr {{ border-color: rgba(255,255,255,.18); }}
[data-testid="stSidebar"] [role="radiogroup"] {{ gap: .3rem; }}
[data-testid="stSidebar"] [role="radiogroup"] > label {{
    background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.10);
    border-radius: 10px; padding: .5rem .8rem; transition: all .18s ease; width: 100%;
}}
[data-testid="stSidebar"] [role="radiogroup"] > label:hover {{
    background: rgba(255,255,255,.16); transform: translateX(3px);
}}
[data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) {{
    background: linear-gradient(90deg, {RED}, #E86A7A); border-color: transparent;
    box-shadow: 0 4px 14px rgba(209,73,91,.45);
}}

/* kartu metrik */
[data-testid="stMetric"] {{
    background: #FFFFFF; border-radius: 16px; padding: 1rem 1.2rem;
    border: 1px solid #E3E9F4; border-left: 5px solid {RED};
    box-shadow: 0 6px 18px rgba(27,42,73,.07); transition: transform .18s ease, box-shadow .18s ease;
}}
[data-testid="stMetric"]:hover {{ transform: translateY(-3px); box-shadow: 0 12px 26px rgba(27,42,73,.12); }}
[data-testid="stMetricLabel"] * {{ color: #5B6788 !important; font-weight: 600; font-size: .85rem; }}
[data-testid="stMetricValue"] {{ color: {NAVY}; font-weight: 800; }}

/* tab */
[data-baseweb="tab-list"] {{ gap: .4rem; border-bottom: 2px solid #DDE4F1; }}
[data-baseweb="tab"] {{
    border-radius: 10px 10px 0 0; padding: .55rem 1.1rem; font-weight: 600; color: #5B6788;
}}
[data-baseweb="tab"]:hover {{ background: #EAF0FA; }}
[aria-selected="true"][data-baseweb="tab"] {{ color: {RED}; background: #FFFFFF; }}
[data-baseweb="tab-highlight"] {{ background-color: {RED}; height: 3px; }}

/* formulir prediksi */
[data-testid="stForm"] {{
    background: #FFFFFF; border: 1px solid #E3E9F4; border-radius: 18px; padding: 1.4rem 1.6rem;
    box-shadow: 0 8px 24px rgba(27,42,73,.07);
}}
[data-baseweb="select"] > div, [data-baseweb="input"] > div, [data-testid="stNumberInput"] input {{
    border-radius: 10px !important; background: #F5F7FB;
}}

/* tombol */
.stButton > button, [data-testid="stFormSubmitButton"] > button {{
    background: linear-gradient(90deg, {RED}, #E86A7A); color: #FFFFFF; border: none;
    border-radius: 12px; padding: .6rem 1.8rem; font-weight: 700; letter-spacing: .3px;
    box-shadow: 0 6px 16px rgba(209,73,91,.35); transition: all .18s ease;
}}
.stButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover {{
    transform: translateY(-2px); box-shadow: 0 10px 22px rgba(209,73,91,.45); color: #FFFFFF; border: none;
}}

/* grafik, gambar, tabel */
[data-testid="stImage"] img {{
    border-radius: 14px; background: #FFFFFF; padding: .6rem;
    border: 1px solid #E3E9F4; box-shadow: 0 6px 18px rgba(27,42,73,.07);
}}
[data-testid="stDataFrame"] {{
    border-radius: 14px; overflow: hidden; border: 1px solid #E3E9F4; box-shadow: 0 6px 18px rgba(27,42,73,.06);
}}

/* kotak info/sukses/error, expander, progress */
[data-testid="stAlert"] {{ border-radius: 14px; border: none; box-shadow: 0 4px 14px rgba(27,42,73,.07); }}
[data-testid="stExpander"] {{
    background: #FFFFFF; border: 1px solid #E3E9F4; border-radius: 14px; overflow: hidden;
}}
[data-testid="stProgress"] > div > div {{ border-radius: 999px; height: .7rem; }}
[data-testid="stProgress"] > div > div > div {{ background: linear-gradient(90deg, {GREEN}, #E9B949, {RED}); }}
hr {{ border-color: #DDE4F1 !important; }}
code {{ color: {RED}; background: #FBE9EC; border-radius: 6px; }}

/* sembunyikan menu & footer bawaan Streamlit */
#MainMenu, footer {{ visibility: hidden; }}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PAGES = ["Beranda", "Eksplorasi Data", "Prediksi Churn", "Evaluasi Model", "Tentang Proyek"]


# ------------------------------------------------------------------ data & model (di-cache)
@st.cache_data
def get_data():
    return mu.load_clean()


@st.cache_resource
def get_artifacts():
    return mu.train_all()


@st.cache_data
def get_test_table():
    return mu.test_table(get_artifacts())


df = get_data()
art = get_artifacts()

st.sidebar.title("Prediksi Churn Telco")
st.sidebar.caption("Tugas Kecerdasan Buatan")
page = st.sidebar.radio("Navigasi", PAGES)
st.sidebar.markdown("---")
st.sidebar.markdown("**Kelompok**  \nNicholas Reiner Yorian (32250109)  \nMarcell Christian Dharmawan (32250130)")


def fig_to_st(fig):
    st.pyplot(fig)
    plt.close(fig)


# ------------------------------------------------------------------ BERANDA
def page_home():
    st.title("📡 Prediksi Customer Churn Perusahaan Telekomunikasi")
    st.write("Aplikasi ini memprediksi apakah seorang pelanggan akan **berhenti berlangganan (churn)** "
             "berdasarkan profil, layanan, dan tagihannya, menggunakan **Logistic Regression** (baseline) dan "
             "**Random Forest** (pembanding).")

    n = len(df)
    churn_rate = df["ChurnBin"].mean() * 100
    tt = get_test_table()
    best_f1 = tt.loc[f"Random Forest (thr {mu.THRESHOLDS['Random Forest']:.2f})", "F1"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah pelanggan", f"{n:,}")
    c2.metric("Tingkat churn", f"{churn_rate:.1f}%")
    c3.metric("Jumlah fitur", f"{len(art['columns'])}")
    c4.metric("F1 churn (RF, data uji)", f"{best_f1:.3f}")

    st.subheader("Mengapa penting?")
    st.write("Mempertahankan pelanggan lama jauh lebih murah daripada mencari pelanggan baru. Jika pelanggan berisiko "
             "dapat dikenali lebih awal, tim pemasaran bisa menawarkan program retensi secara tertarget.")

    st.subheader("Cara memakai aplikasi")
    st.markdown(
        "1. **Eksplorasi Data**: lihat pola churn menurut kontrak, layanan, tenure, dan lainnya.\n"
        "2. **Prediksi Churn**: isi profil seorang pelanggan lalu lihat peluang churn dan faktor penyebabnya.\n"
        "3. **Evaluasi Model**: bandingkan kinerja kedua model pada data uji.\n"
        "4. **Tentang Proyek**: metodologi, keterbatasan, dan tautan repositori.")

    st.subheader("Temuan utama (data latih, sesuai laporan)")
    st.markdown(
        "- Pelanggan **kontrak bulanan** churn 42,7%, sedangkan kontrak 2 tahun hanya 2,9%.\n"
        "- Pelanggan **baru (tenure 0-6 bulan)** churn 52,2%; yang sudah > 4 tahun hanya 9,9%.\n"
        "- Pengguna **fiber optic** (42,1%) dan pembayar **electronic check** (45,7%) jauh lebih rentan.\n"
        "- Random Forest sedikit unggul atas Logistic Regression, namun selisihnya kecil.")


# ------------------------------------------------------------------ EDA
def page_eda():
    st.title("📊 Eksplorasi Data")
    st.caption("Seluruh data (7.043 pelanggan). Di laporan, EDA dilakukan hanya pada data latih.")

    tab1, tab2, tab3, tab4 = st.tabs(["Ringkasan", "Fitur kategorik", "Fitur numerik", "Gambar dari laporan"])

    with tab1:
        a, b = st.columns(2)
        with a:
            st.markdown("**Distribusi target**")
            counts = df["Churn"].value_counts()
            fig, ax = plt.subplots(figsize=(4.5, 3.5))
            ax.bar(["Bertahan", "Churn"], [counts["No"], counts["Yes"]], color=[GREEN, RED])
            for i, v in enumerate([counts["No"], counts["Yes"]]):
                ax.text(i, v + 60, f"{v:,}\n({v / len(df) * 100:.1f}%)", ha="center")
            ax.set_ylim(0, counts.max() * 1.2)
            ax.set_ylabel("Jumlah pelanggan")
            fig_to_st(fig)
        with b:
            st.markdown("**Statistik deskriptif (numerik)**")
            st.dataframe(df[mu.NUM_COLS].describe().T.round(2))
            st.markdown("**Rata-rata per kelas**")
            st.dataframe(df.groupby("Churn")[mu.NUM_COLS].mean().round(2))
        st.markdown("**Contoh data**")
        st.dataframe(df.drop(columns=["ChurnBin"]).head(10))

    with tab2:
        feat = st.selectbox("Pilih fitur kategorik", art["cat_cols"], index=art["cat_cols"].index("Contract"))
        t = df.groupby(feat)["ChurnBin"].agg(["mean", "size"]).sort_values("mean", ascending=False)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(t.index.astype(str), t["mean"] * 100, color=RED)
        for i, (m, n) in enumerate(zip(t["mean"] * 100, t["size"])):
            ax.text(i, m + 0.8, f"{m:.1f}%\n(n={n:,})", ha="center", fontsize=8)
        ax.axhline(df["ChurnBin"].mean() * 100, ls="--", c="gray", lw=1)
        ax.set_ylabel("% churn")
        ax.set_title(f"Tingkat churn menurut {feat} (garis putus-putus = rata-rata keseluruhan)")
        ax.set_ylim(0, max(60, (t["mean"] * 100).max() + 12))
        plt.setp(ax.get_xticklabels(), rotation=15)
        fig_to_st(fig)

    with tab3:
        feat = st.selectbox("Pilih fitur numerik", mu.NUM_COLS, index=0)
        a, b = st.columns(2)
        with a:
            fig, ax = plt.subplots(figsize=(5, 3.8))
            sns.histplot(data=df, x=feat, hue="Churn", stat="density", common_norm=False,
                         palette={"No": GREEN, "Yes": RED}, element="step", bins=30, ax=ax)
            ax.set_title(f"Sebaran {feat}")
            fig_to_st(fig)
        with b:
            fig, ax = plt.subplots(figsize=(5, 3.8))
            sns.boxplot(data=df, x="Churn", y=feat, hue="Churn", palette={"No": GREEN, "Yes": RED},
                        legend=False, ax=ax)
            ax.set_title(f"{feat} menurut churn")
            fig_to_st(fig)
        corr = df[mu.NUM_COLS + ["ChurnBin"]].corr()
        fig, ax = plt.subplots(figsize=(5, 3.8))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
        ax.set_title("Korelasi fitur numerik dan churn")
        fig_to_st(fig)
        st.info("`tenure` dan `TotalCharges` berkorelasi sangat kuat (r ≈ 0,83): koefisien numerik pada "
                "Logistic Regression perlu dibaca hati-hati.")

    with tab4:
        st.write("Gambar-gambar berikut dihasilkan dari notebook dan dipakai pada laporan.")
        for fname, cap in [("figures/02_churn_kontrak_internet_bayar.png", "Churn menurut kontrak, internet, dan pembayaran"),
                           ("figures/04_churn_tenure_techsupport.png", "Churn menurut tenure dan dukungan teknis"),
                           ("figures/05_asosiasi_fitur.png", "Kekuatan asosiasi fitur dengan churn")]:
            try:
                st.image(str(mu.BASE_DIR / fname), caption=cap)
            except Exception:
                st.warning(f"Gambar {fname} tidak ditemukan.")


# ------------------------------------------------------------------ PREDIKSI
def recommendations(row):
    recs = []
    if row["Contract"] == "Month-to-month":
        recs.append("Tawarkan insentif migrasi ke kontrak 1 atau 2 tahun (diskon atau bonus layanan).")
    if row["PaymentMethod"] == "Electronic check":
        recs.append("Dorong pembayaran otomatis (transfer bank/kartu kredit) dengan cashback kecil.")
    if row["InternetService"] != "No" and row["TechSupport"] == "No":
        recs.append("Tawarkan paket dukungan teknis atau uji coba gratis.")
    if row["InternetService"] != "No" and row["OnlineSecurity"] == "No":
        recs.append("Tawarkan paket keamanan online sebagai bundel.")
    if row["tenure"] <= 6:
        recs.append("Pelanggan baru: lakukan program onboarding dan hubungi secara proaktif pada 6 bulan pertama.")
    if row["InternetService"] == "Fiber optic":
        recs.append("Pastikan kualitas layanan fiber optic dan tinjau kesesuaian harga paket.")
    return recs


def page_predict():
    st.title("🔮 Prediksi Churn Pelanggan")
    st.write("Isi profil pelanggan, lalu klik **Prediksi**. Hasil bersifat probabilistik dan hanya alat bantu keputusan.")

    opts = art["options"]
    with st.form("form_pelanggan"):
        st.subheader("Akun dan tagihan")
        c1, c2, c3 = st.columns(3)
        with c1:
            tenure = st.slider("Lama berlangganan (bulan)", min_value=0, max_value=72, value=12)
            contract = st.selectbox("Jenis kontrak", opts["Contract"], index=opts["Contract"].index("Month-to-month"))
        with c2:
            monthly = st.number_input("Tagihan bulanan (USD)", min_value=15.0, max_value=130.0, value=70.0, step=1.0)
            payment = st.selectbox("Metode pembayaran", opts["PaymentMethod"],
                                   index=opts["PaymentMethod"].index("Electronic check"))
        with c3:
            paperless = st.selectbox("Tagihan tanpa kertas (paperless)", opts["PaperlessBilling"],
                                     index=opts["PaperlessBilling"].index("Yes"))
            total_override = st.checkbox("Isi total tagihan manual (default: tenure x tagihan bulanan)", value=False)
            total_manual = st.number_input("Total tagihan manual (USD)", min_value=0.0, max_value=9000.0,
                                           value=float(12 * 70.0), step=10.0)

        st.subheader("Demografi")
        d1, d2, d3, d4 = st.columns(4)
        gender = d1.selectbox("Gender", opts["gender"], index=0)
        senior = d2.selectbox("Lansia (SeniorCitizen)", opts["SeniorCitizen"], index=opts["SeniorCitizen"].index("No"))
        partner = d3.selectbox("Punya pasangan", opts["Partner"], index=opts["Partner"].index("No"))
        dependents = d4.selectbox("Punya tanggungan", opts["Dependents"], index=opts["Dependents"].index("No"))

        st.subheader("Layanan")
        s1, s2 = st.columns(2)
        phone = s1.selectbox("Layanan telepon", opts["PhoneService"], index=opts["PhoneService"].index("Yes"))
        multi = s1.selectbox("Banyak jalur telepon (jika ada telepon)", opts["MultipleLines"],
                             index=opts["MultipleLines"].index("No"))
        internet = s2.selectbox("Layanan internet", opts["InternetService"],
                                index=opts["InternetService"].index("Fiber optic"))
        st.caption("Layanan tambahan di bawah hanya berlaku jika pelanggan memiliki layanan internet.")
        a1, a2, a3 = st.columns(3)
        addons = {}
        for i, col in enumerate(mu.ADDON_COLS):
            holder = [a1, a2, a3][i % 3]
            addons[col] = holder.selectbox(col, opts[col], index=opts[col].index("No"))

        model_choice = st.radio("Model yang dipakai untuk keputusan akhir", mu.MODEL_NAMES, index=1, horizontal=True)
        submitted = st.form_submit_button("Prediksi")

    if not submitted:
        st.info("Isi formulir lalu tekan **Prediksi**.")
        return

    # aturan konsistensi data
    if internet == "No":
        addons = {c: "No" for c in mu.ADDON_COLS}
    if phone == "No":
        multi = "No"
    total = float(total_manual) if total_override else float(tenure) * float(monthly)

    row = {"gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
           "tenure": int(tenure), "PhoneService": phone, "MultipleLines": multi, "InternetService": internet,
           "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": payment,
           "MonthlyCharges": float(monthly), "TotalCharges": total}
    row.update(addons)

    probs, X_new = mu.predict_customer(art, row)
    p = probs[model_choice]
    thr = mu.THRESHOLDS[model_choice]
    is_churn = p >= thr

    st.markdown("---")
    st.subheader("Hasil prediksi")
    r1, r2, r3 = st.columns(3)
    r1.metric(f"Peluang churn ({model_choice})", f"{p * 100:.1f}%")
    r2.metric("Threshold keputusan", f"{thr:.2f}")
    r3.metric("Keputusan", "BERISIKO CHURN" if is_churn else "Cenderung bertahan")
    st.progress(float(min(max(p, 0.0), 1.0)))

    if is_churn:
        st.error(f"Pelanggan ini **berisiko churn** (peluang {p * 100:.1f}% ≥ threshold {thr:.2f}).")
    else:
        st.success(f"Pelanggan ini **cenderung bertahan** (peluang {p * 100:.1f}% < threshold {thr:.2f}).")

    other = [m for m in mu.MODEL_NAMES if m != model_choice][0]
    st.caption(f"Sebagai pembanding, {other} memberi peluang {probs[other] * 100:.1f}% "
               f"(threshold {mu.THRESHOLDS[other]:.2f}).")

    left, right = st.columns(2)
    with left:
        st.markdown("**Faktor yang paling memengaruhi (Logistic Regression)**")
        contrib = mu.lr_contributions(art, X_new)
        show = pd.concat([contrib.head(5), contrib.tail(5)]).drop_duplicates()
        fig, ax = plt.subplots(figsize=(5.5, 4))
        ax.barh(show.index, show.values, color=[GREEN if v < 0 else RED for v in show.values])
        ax.axvline(0, c="k", lw=0.8)
        ax.set_xlabel("Kontribusi ke skor log-odds (merah = menaikkan risiko)")
        fig_to_st(fig)
        st.caption("Kontribusi = koefisien x nilai terstandardisasi. Menunjukkan asosiasi, bukan sebab-akibat.")
    with right:
        st.markdown("**Saran tindakan retensi (berbasis aturan sederhana)**")
        recs = recommendations(row)
        if recs:
            for r in recs:
                st.markdown(f"- {r}")
        else:
            st.write("Tidak ada faktor risiko menonjol berdasarkan aturan sederhana.")
        with st.expander("Lihat data input yang dipakai"):
            st.dataframe(X_new.T.rename(columns={0: "nilai"}).astype(str))


# ------------------------------------------------------------------ EVALUASI
def page_eval():
    st.title("📈 Evaluasi Model")
    st.write("Seluruh metrik dihitung pada **data uji** (20% data, 1.409 pelanggan, 374 churn) yang tidak dipakai saat pelatihan. "
             "Kelas positif = churn.")

    tt = get_test_table()
    st.subheader("Perbandingan metrik")
    show = tt.copy()
    for c in ["TN", "FP", "FN", "TP"]:
        show[c] = show[c].astype(int)
    st.dataframe(show.round(3))
    st.caption("Threshold optimal (0,60 untuk LR; 0,56 untuk RF) dipilih memaksimalkan F1 pada prediksi out-of-fold data latih, "
               "bukan dari data uji. Baseline naif 'semua bertahan' memberi akurasi 0,735 dengan recall churn 0.")

    st.subheader("Matriks konfusi (threshold optimal)")
    Xt, yt = art["X_test"], art["y_test"]
    cols = st.columns(2)
    for col, name in zip(cols, mu.MODEL_NAMES):
        with col:
            m = art["models"][name]
            pred = (m.predict_proba(Xt)[:, 1] >= mu.THRESHOLDS[name]).astype(int)
            fig, ax = plt.subplots(figsize=(4.2, 3.6))
            ConfusionMatrixDisplay.from_predictions(yt, pred, display_labels=["Bertahan", "Churn"],
                                                    cmap="Blues", colorbar=False, ax=ax)
            ax.set_title(f"{name} (thr {mu.THRESHOLDS[name]:.2f})", fontsize=10)
            ax.grid(False)
            fig_to_st(fig)

    st.subheader("Kurva ROC dan Precision-Recall")
    c1, c2 = st.columns(2)
    fig1, ax1 = plt.subplots(figsize=(5, 4))
    fig2, ax2 = plt.subplots(figsize=(5, 4))
    for name in mu.MODEL_NAMES:
        proba = art["models"][name].predict_proba(Xt)[:, 1]
        RocCurveDisplay.from_predictions(yt, proba, name=name, ax=ax1)
        PrecisionRecallDisplay.from_predictions(yt, proba, name=name, ax=ax2)
    ax1.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax1.set_title("Kurva ROC")
    ax2.axhline(yt.mean(), ls="--", c="gray", lw=0.8)
    ax2.set_title("Kurva Precision-Recall")
    with c1:
        fig_to_st(fig1)
    with c2:
        fig_to_st(fig2)

    st.subheader("Faktor terpenting")
    c1, c2 = st.columns(2)
    coef = mu.lr_coefficients(art)
    top = pd.concat([coef.head(8), coef.tail(8)])
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.barh(top.index, top.values, color=[GREEN if v < 0 else RED for v in top.values])
    ax.set_title("Logistic Regression: koefisien\n(merah = menaikkan peluang churn)", fontsize=10)
    with c1:
        fig_to_st(fig)
    imp = mu.feature_importance(art, 12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.barh(imp.index, imp.values, color=BLUE)
    ax.set_title("Random Forest: feature importance", fontsize=10)
    with c2:
        fig_to_st(fig)

    st.subheader("Kesimpulan singkat")
    st.markdown(
        "- **Random Forest (tuned)** sedikit lebih baik pada data uji (F1 0,636 vs 0,610; PR-AUC 0,657 vs 0,634), "
        "tetapi selisihnya kecil dan hanya sebagian signifikan menurut bootstrap (selisih ROC-AUC tidak signifikan).\n"
        "- **Logistic Regression** tetap layak bila interpretabilitas lebih penting.\n"
        "- Precision ≈ 0,54-0,56: sekitar 44-46% pelanggan yang ditandai berisiko sebenarnya tidak churn.")


# ------------------------------------------------------------------ TENTANG
def page_about():
    st.title("ℹ️ Tentang Proyek")
    st.markdown("""
**Mata kuliah:** Kecerdasan Buatan

**Kelompok:**
- Nicholas Reiner Yorian (32250109)
- Marcell Christian Dharmawan (32250130)

### Dataset
*Telco Customer Churn* (IBM Sample Data Sets, Kaggle): 7.043 pelanggan, 21 kolom (3 numerik, 16 kategorik, 1 target, 1 identitas).
Sumber: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

### Metodologi singkat
1. **Prapemrosesan:** `TotalCharges` kosong (11 pelanggan baru, tenure 0) diisi 0; kategori "No internet/phone service" digabung ke "No";
   one-hot encoding + standardisasi di dalam `Pipeline` (tanpa data leakage); split 80:20 stratified.
2. **EDA:** churn jauh lebih tinggi pada kontrak bulanan, tenure pendek, fiber optic, dan electronic check.
3. **Imbalance (26,5% churn):** `class_weight="balanced"` dipilih setelah dibandingkan dengan random oversampling (hanya pada data latih per fold).
4. **Model:** Logistic Regression (baseline) dan Random Forest (pembanding), tuning dengan 5-fold stratified CV (optimasi PR-AUC),
   lalu threshold keputusan dioptimalkan dari prediksi out-of-fold.

### Keterbatasan
- Kinerja moderat (PR-AUC ≈ 0,66); prediksi bukan kepastian.
- Data satu periode dari satu perusahaan (sampel IBM); belum tentu berlaku pada pasar lain.
- Faktor yang ditampilkan adalah asosiasi, bukan sebab-akibat.
- Threshold berbasis F1 tidak memperhitungkan biaya retensi sebenarnya.
- Aplikasi ini untuk keperluan pembelajaran, bukan sistem keputusan produksi.

### Repositori dan artikel
Isi tautan GitHub dan Medium kelompok pada bagian ini sebelum dikumpulkan (lihat `README.md`).
""")


{"Beranda": page_home, "Eksplorasi Data": page_eda, "Prediksi Churn": page_predict,
 "Evaluasi Model": page_eval, "Tentang Proyek": page_about}[page]()
