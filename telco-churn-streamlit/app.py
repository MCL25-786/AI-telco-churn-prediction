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

/* paksa teks area utama gelap & terbaca (aman di tema terang maupun gelap) */
[data-testid="stMain"], [data-testid="stMain"] p, [data-testid="stMain"] li,
[data-testid="stMain"] label, [data-testid="stMain"] label p, [data-testid="stMain"] label span,
[data-testid="stMain"] [data-testid="stMarkdownContainer"], [data-testid="stMain"] [data-testid="stMarkdownContainer"] * ,
[data-testid="stMain"] [data-testid="stCaptionContainer"], [data-testid="stMain"] [data-testid="stCaptionContainer"] * {{
    color: {INK};
}}
[data-testid="stMain"] [data-testid="stCaptionContainer"], [data-testid="stMain"] [data-testid="stCaptionContainer"] * {{ color: #5B6788; }}
[data-testid="stMain"] h1, [data-testid="stMain"] h2, [data-testid="stMain"] h3 {{ color: {NAVY} !important; }}
[data-testid="stMain"] code {{ color: {RED}; }}
[data-testid="stMain"] [data-baseweb="select"] *, [data-testid="stMain"] input, [data-testid="stMain"] textarea {{
    color: {INK} !important; -webkit-text-fill-color: {INK};
}}
[data-testid="stMain"] [data-baseweb="select"] svg {{ fill: {INK}; }}
[data-testid="stMain"] [data-baseweb="tab"] {{ color: #5B6788; }}
[data-testid="stMain"] [aria-selected="true"][data-baseweb="tab"] {{ color: {RED}; }}
[data-testid="stMain"] [data-testid="stMetricLabel"] * {{ color: #5B6788; }}
[data-testid="stMain"] [data-testid="stMetricValue"], [data-testid="stMain"] [data-testid="stMetricValue"] * {{ color: {NAVY}; }}
[data-testid="stMain"] button, [data-testid="stMain"] button p, [data-testid="stMain"] button span {{ color: #FFFFFF; }}
[data-testid="stMain"] [data-testid="stExpander"] summary, [data-testid="stMain"] [data-testid="stExpander"] summary * {{ color: {INK}; }}

/* banner */
.hero {{ margin: 0 0 1.4rem 0; border-radius: 20px; box-shadow: 0 14px 34px rgba(27,42,73,.22); overflow: hidden; }}
.hero svg {{ display: block; width: 100%; height: auto; }}
.side-logo {{ text-align: left; margin: .4rem 0 .2rem 0; }}

/* menu navigasi sidebar: lebih besar & mudah ditekan */
[data-testid="stSidebar"] [role="radiogroup"] > label {{ padding: .7rem 1rem; font-weight: 600; font-size: 1.02rem; }}
[data-testid="stSidebar"] [role="radiogroup"] > label p {{ font-size: 1.02rem; }}

/* ===== paksa semua widget terang (tidak bergantung pada tema bawaan) ===== */
[data-testid="stMain"] [data-baseweb="select"] > div {{
    background: #F5F7FB !important; border: 1px solid #D5DCEB !important; border-radius: 10px !important;
}}
[data-testid="stMain"] [data-baseweb="select"] > div:hover {{ border-color: {RED} !important; }}
[data-testid="stMain"] [data-baseweb="select"] div, [data-testid="stMain"] [data-baseweb="select"] span {{
    color: {INK} !important; -webkit-text-fill-color: {INK} !important; opacity: 1 !important;
}}
[data-testid="stMain"] [data-baseweb="select"] svg {{ fill: {INK} !important; }}

/* daftar pilihan dropdown (muncul di luar area utama) */
[data-baseweb="popover"] [data-baseweb="menu"], [data-baseweb="popover"] ul, [data-baseweb="popover"] > div {{
    background: #FFFFFF !important; border-radius: 12px !important;
}}
[data-baseweb="popover"] li, [data-baseweb="popover"] li * , [data-baseweb="popover"] [role="option"],
[data-baseweb="popover"] [role="option"] * {{ color: {INK} !important; background: transparent; }}
[data-baseweb="popover"] li:hover, [data-baseweb="popover"] [role="option"]:hover,
[data-baseweb="popover"] [aria-selected="true"] {{ background: #FBE9EC !important; }}

/* kolom angka + tombol +/- */
[data-testid="stMain"] [data-baseweb="input"], [data-testid="stMain"] [data-baseweb="base-input"],
[data-testid="stMain"] [data-testid="stNumberInputContainer"] {{
    background: #F5F7FB !important; border-radius: 10px !important; border-color: #D5DCEB !important;
}}
[data-testid="stMain"] [data-testid="stNumberInput"] button {{
    background: #E3E9F4 !important; color: {INK} !important; border: none !important; box-shadow: none !important;
}}
[data-testid="stMain"] [data-testid="stNumberInput"] button:hover {{ background: #FBE9EC !important; transform: none; }}
[data-testid="stMain"] [data-testid="stNumberInput"] button *, [data-testid="stMain"] [data-testid="stNumberInput"] svg {{
    color: {INK} !important; fill: {INK} !important;
}}

/* checkbox */
[data-testid="stMain"] label[data-baseweb="checkbox"] > span:first-child {{
    background: #FFFFFF !important; border: 2px solid #9AA7C2 !important; border-radius: 6px !important;
}}
[data-testid="stMain"] label[data-baseweb="checkbox"]:has(input:checked) > span:first-child {{
    background: {RED} !important; border-color: {RED} !important;
}}

/* radio: area utama & sidebar */
[data-testid="stMain"] label[data-baseweb="radio"] > div:first-child {{
    background: #FFFFFF !important; border: 2px solid #9AA7C2 !important;
}}
[data-testid="stMain"] label[data-baseweb="radio"]:has(input:checked) > div:first-child {{
    background: {RED} !important; border-color: {RED} !important;
}}
[data-testid="stSidebar"] label[data-baseweb="radio"]:not(:has(input:checked)) > div:first-child {{
    background: rgba(255,255,255,.14) !important; border: 2px solid rgba(255,255,255,.75) !important;
}}
[data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked) > div:first-child {{
    background: #FFFFFF !important; border-color: #FFFFFF !important;
}}

/* slider */
[data-testid="stMain"] [data-testid="stSlider"] [data-testid="stTickBar"] * {{ color: #5B6788 !important; }}
[data-testid="stMain"] [data-testid="stSlider"] [role="slider"] {{ background: {RED} !important; }}

/* kode inline & blok kode */
[data-testid="stMain"] code, [data-testid="stMain"] [data-testid="stMarkdownContainer"] code {{
    background: #FBE9EC !important; color: {RED} !important; border-radius: 6px; padding: .1rem .4rem;
}}
[data-testid="stMain"] pre, [data-testid="stMain"] [data-testid="stCode"] {{ background: #EEF2F9 !important; }}
[data-testid="stMain"] pre code {{ background: transparent !important; color: {INK} !important; }}

/* toolbar atas (Share, dll.) */
[data-testid="stHeader"] *, [data-testid="stToolbar"] * {{ color: {INK} !important; }}

/* ===== putaran 2: semua lapisan dalam widget di formulir dibuat terang ===== */
:root, .stApp, [data-testid="stApp"] {{ color-scheme: light !important; }}
[data-testid="stForm"], [data-testid="stForm"] > div {{ background-color: #FFFFFF !important; }}

/* kotak pilihan: lapisan luar terang, semua lapisan dalam transparan agar tidak ada blok hitam */
[data-testid="stMain"] [data-baseweb="select"] > div {{ background-color: #F5F7FB !important; }}
[data-testid="stMain"] [data-baseweb="select"] > div * {{ background-color: transparent !important; }}
[data-testid="stMain"] [data-baseweb="select"] input {{
    background-color: transparent !important; color: {INK} !important; -webkit-text-fill-color: {INK} !important;
}}
[data-testid="stMain"] [data-baseweb="select"] [data-baseweb="tag"] {{ background-color: #FBE9EC !important; }}

/* kolom angka */
[data-testid="stMain"] [data-baseweb="input"] > div, [data-testid="stMain"] [data-baseweb="base-input"] > div {{
    background-color: transparent !important;
}}
[data-testid="stMain"] [data-baseweb="input"] input, [data-testid="stMain"] [data-baseweb="base-input"] input,
[data-testid="stMain"] [data-testid="stNumberInput"] input {{
    background-color: #F5F7FB !important; color: {INK} !important; -webkit-text-fill-color: {INK} !important;
    caret-color: {RED};
}}
[data-testid="stMain"] [data-testid="stNumberInputContainer"] {{ border: 1px solid #D5DCEB !important; overflow: hidden; }}

/* slider: angka, label, dan jalur */
[data-testid="stMain"] [data-testid="stSlider"] div[data-baseweb="slider"] > div > div {{ background-color: transparent; }}
[data-testid="stMain"] [data-testid="stSliderThumbValue"], [data-testid="stMain"] [data-testid="stSliderThumbValue"] * {{
    color: {RED} !important; background: transparent !important; font-weight: 700;
}}
[data-testid="stMain"] [data-testid="stSliderTickBarMin"], [data-testid="stMain"] [data-testid="stSliderTickBarMax"] {{
    color: #5B6788 !important; background: transparent !important;
}}

/* label & teks bantuan di dalam formulir */
[data-testid="stForm"] label, [data-testid="stForm"] label *, [data-testid="stForm"] p,
[data-testid="stForm"] [data-testid="stWidgetLabel"] * {{ color: {INK} !important; }}
[data-testid="stForm"] [data-testid="stCaptionContainer"] * {{ color: #5B6788 !important; }}
[data-testid="stForm"] [data-testid="stTooltipIcon"] svg {{ fill: #5B6788 !important; }}

/* tombol Prediksi tetap putih di atas gradasi merah */
[data-testid="stFormSubmitButton"] > button, [data-testid="stFormSubmitButton"] > button * {{ color: #FFFFFF !important; }}

/* ===== putaran 3: pemilih lebih luas untuk kotak pilihan, dropdown, checkbox, radio ===== */
[data-testid="stSelectbox"] [data-baseweb="select"], [data-testid="stSelectbox"] [data-baseweb="select"] *,
[data-testid="stMultiSelect"] [data-baseweb="select"], [data-testid="stMultiSelect"] [data-baseweb="select"] * {{
    background-color: #F5F7FB !important; color: {INK} !important; -webkit-text-fill-color: {INK} !important; opacity: 1 !important;
}}
[data-testid="stSelectbox"] [data-baseweb="select"] > div {{
    border: 1px solid #D5DCEB !important; border-radius: 10px !important;
}}
[data-testid="stSelectbox"] [data-baseweb="select"] > div:hover, [data-testid="stSelectbox"] [data-baseweb="select"] > div:focus-within {{
    border-color: {RED} !important;
}}
[data-testid="stSelectbox"] svg {{ fill: {INK} !important; color: {INK} !important; }}

/* daftar dropdown yang terbuka */
[data-testid="stSelectboxVirtualDropdown"], [data-testid="stSelectboxVirtualDropdown"] *,
[role="listbox"], [role="listbox"] *, [data-baseweb="menu"], [data-baseweb="menu"] *,
[data-baseweb="popover"] > div, [data-baseweb="popover"] > div > div {{
    background-color: #FFFFFF !important; color: {INK} !important; -webkit-text-fill-color: {INK} !important;
}}
[data-baseweb="popover"] {{ filter: drop-shadow(0 10px 24px rgba(27,42,73,.18)); }}
[role="option"]:hover, [role="option"]:hover *, [role="option"][aria-selected="true"], [role="option"][aria-selected="true"] *,
[data-baseweb="menu"] li:hover, [data-baseweb="menu"] li:hover * {{ background-color: #FBE9EC !important; }}

/* checkbox */
[data-testid="stCheckbox"] label > span:first-child, [data-testid="stCheckbox"] [data-baseweb="checkbox"] > span:first-child {{
    background-color: #FFFFFF !important; border: 2px solid #9AA7C2 !important; border-radius: 6px !important;
}}
[data-testid="stCheckbox"] label:has(input:checked) > span:first-child,
[data-testid="stCheckbox"] [data-baseweb="checkbox"]:has(input:checked) > span:first-child {{
    background-color: {RED} !important; border-color: {RED} !important;
}}
[data-testid="stCheckbox"] label *, [data-testid="stCheckbox"] p {{ color: {INK} !important; }}

/* radio di area utama */
[data-testid="stMain"] [role="radiogroup"] label > div:first-child {{
    background-color: #FFFFFF !important; border: 2px solid #9AA7C2 !important;
}}
[data-testid="stMain"] [role="radiogroup"] label:has(input:checked) > div:first-child {{
    background-color: {RED} !important; border-color: {RED} !important;
}}
[data-testid="stMain"] [role="radiogroup"] label * {{ color: {INK} !important; }}

/* radio di sidebar (bulatan menu) */
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {{
    background-color: rgba(255,255,255,.18) !important; border: 2px solid rgba(255,255,255,.8) !important;
}}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) > div:first-child {{
    background-color: #FFFFFF !important; border-color: #FFFFFF !important;
}}

/* sembunyikan menu & footer bawaan Streamlit */
footer {{ visibility: hidden; }}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

HERO_HTML = (
    '<div class="hero"><svg viewBox="0 0 1200 230" xmlns="http://www.w3.org/2000/svg" preserveAspectRatio="xMidYMid slice">'
    '<defs><linearGradient id="hg" x1="0" y1="0" x2="1" y2="1">'
    '<stop offset="0" stop-color="#1B2A49"/><stop offset="0.6" stop-color="#3D5A80"/><stop offset="1" stop-color="#D1495B"/></linearGradient>'
    '<radialGradient id="hglow" cx="0.78" cy="0.5" r="0.5"><stop offset="0" stop-color="#FFFFFF" stop-opacity="0.28"/>'
    '<stop offset="1" stop-color="#FFFFFF" stop-opacity="0"/></radialGradient></defs>'
    '<rect width="1200" height="230" fill="url(#hg)"/><rect width="1200" height="230" fill="url(#hglow)"/>'
    '<g fill="none" stroke="#FFFFFF" stroke-opacity="0.14" stroke-width="2">'
    '<circle cx="930" cy="75" r="45"/><circle cx="930" cy="75" r="95"/><circle cx="930" cy="75" r="150"/><circle cx="930" cy="75" r="210"/>'
    '<path d="M0 205 Q150 160 300 205 T600 205 T900 205 T1200 205"/><path d="M0 220 Q150 180 300 220 T600 220 T900 220 T1200 220"/></g>'
    '<g stroke="#FFFFFF" stroke-opacity="0.28" stroke-width="2">'
    '<line x1="930" y1="75" x2="700" y2="55"/><line x1="930" y1="75" x2="760" y2="170"/><line x1="930" y1="75" x2="1085" y2="45"/>'
    '<line x1="930" y1="75" x2="1120" y2="165"/><line x1="930" y1="75" x2="615" y2="135"/><line x1="930" y1="75" x2="1020" y2="195"/></g>'
    '<g stroke="#FFFFFF" stroke-width="5" stroke-linecap="round" fill="none">'
    '<path d="M930 75 L902 200 M930 75 L958 200 M911 150 L949 150 M917 122 L943 122 M906 178 L954 178"/></g>'
    '<circle cx="930" cy="75" r="9" fill="#FFFFFF"/>'
    '<g stroke="#FFFFFF" stroke-opacity="0.75" stroke-width="3" fill="none" stroke-linecap="round">'
    '<path d="M905 52 Q930 30 955 52"/><path d="M892 38 Q930 5 968 38"/></g>'
    '<g stroke="#FFFFFF" stroke-width="2"><circle cx="700" cy="55" r="12" fill="#4C9F70"/><circle cx="760" cy="170" r="12" fill="#D1495B"/>'
    '<circle cx="1085" cy="45" r="12" fill="#4C9F70"/><circle cx="1120" cy="165" r="12" fill="#4C9F70"/>'
    '<circle cx="615" cy="135" r="12" fill="#D1495B"/><circle cx="1020" cy="195" r="12" fill="#4C9F70"/></g>'
    '<g fill="#FFFFFF" fill-opacity="0.2"><rect x="70" y="150" width="28" height="40" rx="5"/><rect x="110" y="120" width="28" height="70" rx="5"/>'
    '<rect x="150" y="135" width="28" height="55" rx="5"/><rect x="190" y="90" width="28" height="100" rx="5"/>'
    '<rect x="230" y="105" width="28" height="85" rx="5"/><rect x="270" y="60" width="28" height="130" rx="5"/></g>'
    '<polyline points="84,140 124,108 164,124 204,76 244,92 284,44" fill="none" stroke="#FFFFFF" stroke-width="5" '
    'stroke-linecap="round" stroke-linejoin="round"/>'
    '<g fill="#FFFFFF"><circle cx="84" cy="140" r="6"/><circle cx="124" cy="108" r="6"/><circle cx="164" cy="124" r="6"/>'
    '<circle cx="204" cy="76" r="6"/><circle cx="244" cy="92" r="6"/><circle cx="284" cy="44" r="8" fill="#D1495B"/></g>'
    '</svg></div>'
)
LOGO_HTML = (
    '<div class="side-logo"><svg width="60" height="60" viewBox="0 0 60 60" xmlns="http://www.w3.org/2000/svg">'
    '<defs><linearGradient id="lg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#D1495B"/>'
    '<stop offset="1" stop-color="#E9B949"/></linearGradient></defs>'
    '<circle cx="30" cy="30" r="29" fill="url(#lg)"/>'
    '<g stroke="#FFFFFF" stroke-width="3" stroke-linecap="round" fill="none">'
    '<path d="M30 22 L22 46 M30 22 L38 46 M25 37 L35 37"/><path d="M21 17 Q30 9 39 17"/><path d="M16 12 Q30 -1 44 12"/></g>'
    '<circle cx="30" cy="22" r="3.2" fill="#FFFFFF"/></svg></div>'
)
NAV_ICONS = {"Beranda": "🏠", "Eksplorasi Data": "📊", "Prediksi Churn": "🔮",
             "Evaluasi Model": "📈", "Tentang Proyek": "ℹ️"}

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

st.sidebar.markdown(LOGO_HTML, unsafe_allow_html=True)
st.sidebar.title("Prediksi Churn Telco")
st.sidebar.caption("Tugas Kecerdasan Buatan")
page = st.sidebar.radio("Navigasi", PAGES, key="nav", format_func=lambda p: f"{NAV_ICONS[p]}  {p}")
st.sidebar.markdown("---")
st.sidebar.markdown("**Kelompok**  \nNicholas Reiner Yorian (32250109)  \nMarcell Christian Dharmawan (32250130)")


def go_to(target):
    st.session_state["nav"] = target


def fig_to_st(fig):
    st.pyplot(fig)
    plt.close(fig)


# ------------------------------------------------------------------ BERANDA
def page_home():
    st.markdown(HERO_HTML, unsafe_allow_html=True)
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

    b1, b2, b3, b4 = st.columns(4)
    for col, target in zip([b1, b2, b3, b4], ["Eksplorasi Data", "Prediksi Churn", "Evaluasi Model", "Tentang Proyek"]):
        col.button(f"{NAV_ICONS[target]}  {target}", key=f"go_{target}", on_click=go_to, args=(target,),
                   use_container_width=True)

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
