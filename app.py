import re
import time
import unicodedata
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from rapidocr_onnxruntime import RapidOCR

# ==============================================================================
# 1. KONFIGURASI HALAMAN & STATE SESI
# ==============================================================================
st.set_page_config(
    page_title="JUDOLGUARD AI | Sistem Deteksi Spam Perjudian Daring",
    layout="centered",
    initial_sidebar_state="collapsed"
)

if "theme_mode" not in st.session_state:
    st.session_state.theme_mode = "Dark"
if "history_log" not in st.session_state:
    st.session_state.history_log = []

# ==============================================================================
# 2. TOP BAR: IDENTITAS SISTEM & SAKELAR TEMA (DARK / WHITE)
# ==============================================================================
top_col1, top_col2 = st.columns([3.2, 1.3])
with top_col1:
    st.markdown(
        "<div style='font-family:monospace; font-size:0.75rem; font-weight:700; letter-spacing:0.12em; opacity:0.75; padding-top:0.55rem;'>"
        "INFORMATION RETRIEVAL SYSTEM • UTM"
        "</div>",
        unsafe_allow_html=True
    )
with top_col2:
    pilihan_tema = st.radio(
        "Tema Tampilan:",
        ["Dark", "White"],
        horizontal=True,
        label_visibility="collapsed",
        index=0 if st.session_state.theme_mode == "Dark" else 1
    )
    st.session_state.theme_mode = pilihan_tema

is_dark = st.session_state.theme_mode == "Dark"

# ==============================================================================
# 3. DYNAMIC CSS ENGINE (DARK & WHITE GRADIENT + EFEK INTERAKTIF + ANIMASI)
# ==============================================================================
if is_dark:
    bg_app = "radial-gradient(circle at 15% 10%, #172554 0%, #090D16 45%, #030508 100%)"
    text_main = "#F8FAFC"
    text_muted = "#94A3B8"
    card_bg = "rgba(15, 23, 42, 0.82)"
    card_border = "rgba(56, 189, 248, 0.25)"
    hero_grad = "linear-gradient(135deg, rgba(30, 41, 59, 0.92) 0%, rgba(15, 23, 42, 0.98) 50%, rgba(23, 37, 84, 0.92) 100%)"
    title_grad = "linear-gradient(90deg, #FFFFFF 0%, #38BDF8 55%, #818CF8 100%)"
    spec_bg = "rgba(9, 13, 22, 0.72)"
    code_bg = "rgba(2, 6, 23, 0.85)"
    code_color = "#38BDF8"
    badge_bg = "rgba(30, 41, 59, 0.95)"
    shadow_card = "0 18px 40px -15px rgba(0, 0, 0, 0.7)"
else:
    bg_app = "radial-gradient(circle at 15% 10%, #E0F2FE 0%, #F8FAFC 48%, #EEF2FF 100%)"
    text_main = "#0F172A"
    text_muted = "#475569"
    card_bg = "rgba(255, 255, 255, 0.92)"
    card_border = "rgba(37, 99, 235, 0.22)"
    hero_grad = "linear-gradient(135deg, #FFFFFF 0%, #F0F9FF 55%, #EEF2FF 100%)"
    title_grad = "linear-gradient(90deg, #0F172A 0%, #0284C7 55%, #4F46E5 100%)"
    spec_bg = "rgba(241, 245, 249, 0.9)"
    code_bg = "#F1F5F9"
    code_color = "#0369A1"
    badge_bg = "#E2E8F0"
    shadow_card = "0 18px 35px -15px rgba(15, 23, 42, 0.14)"

st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Plus Jakarta Sans', sans-serif;
    }}
    code, pre, .mono-text {{
        font-family: 'JetBrains Mono', monospace !important;
    }}

    .stApp {{
        background: {bg_app};
        color: {text_main};
        transition: background 0.4s ease, color 0.3s ease;
    }}

    #MainMenu, footer, header {{visibility: hidden;}}

    @keyframes fadeSlideUp {{
        0% {{ opacity: 0; transform: translateY(14px) scale(0.985); }}
        100% {{ opacity: 1; transform: translateY(0) scale(1); }}
    }}
    @keyframes pulseGlow {{
        0% {{ box-shadow: 0 0 0 0 rgba(6, 182, 212, 0.45); }}
        70% {{ box-shadow: 0 0 0 12px rgba(6, 182, 212, 0); }}
        100% {{ box-shadow: 0 0 0 0 rgba(6, 182, 212, 0); }}
    }}
    @keyframes fillProgress {{
        0% {{ width: 0%; }}
    }}

    .ai-hero {{
        background: {hero_grad};
        border: 1px solid {card_border};
        border-radius: 22px;
        padding: 2rem 1.8rem;
        margin-bottom: 1.4rem;
        box-shadow: {shadow_card};
        position: relative;
        overflow: hidden;
        animation: fadeSlideUp 0.5s ease-out;
    }}
    .ai-hero::before {{
        content: "";
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 4px;
        background: linear-gradient(90deg, #06B6D4, #2563EB, #7C3AED, #06B6D4);
        background-size: 200% 100%;
    }}
    .status-pill {{
        display: inline-block;
        background: rgba(6, 182, 212, 0.14);
        border: 1px solid rgba(6, 182, 212, 0.45);
        color: #0284C7;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        padding: 0.3rem 0.85rem;
        border-radius: 999px;
        margin-bottom: 0.85rem;
        text-transform: uppercase;
        animation: pulseGlow 2.5s infinite;
    }}
    .hero-title {{
        font-size: 2.15rem;
        font-weight: 800;
        letter-spacing: -0.035em;
        background: {title_grad};
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0 0 0.45rem 0;
        line-height: 1.15;
    }}
    .hero-subtitle {{
        color: {text_muted};
        font-size: 0.95rem;
        line-height: 1.6;
        margin: 0 0 1.3rem 0;
    }}

    .spec-grid {{
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 0.8rem;
    }}
    @media (max-width: 640px) {{
        .spec-grid {{ grid-template-columns: 1fr; }}
        .hero-title {{ font-size: 1.6rem; }}
    }}
    .spec-item {{
        background: {spec_bg};
        border: 1px solid {card_border};
        border-radius: 14px;
        padding: 0.8rem 1rem;
        transition: transform 0.22s ease, border-color 0.22s ease;
    }}
    .spec-item:hover {{
        transform: translateY(-3px);
        border-color: #38BDF8;
    }}
    .spec-label {{
        font-size: 0.68rem;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: {text_muted};
        font-weight: 700;
        margin-bottom: 0.22rem;
    }}
    .spec-value {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.88rem;
        font-weight: 700;
        color: {text_main};
    }}

    .stTabs [data-baseweb="tab-list"] {{
        gap: 6px;
        background-color: {card_bg};
        padding: 6px;
        border-radius: 16px;
        border: 1px solid {card_border};
        box-shadow: {shadow_card};
        flex-wrap: wrap;
    }}
    .stTabs [data-baseweb="tab"] {{
        border-radius: 11px;
        padding: 10px 14px;
        font-weight: 700;
        font-size: 0.82rem;
        letter-spacing: 0.02em;
        color: {text_muted};
        transition: all 0.25s ease;
    }}
    .stTabs [data-baseweb="tab"]:hover {{
        color: {text_main};
        background: rgba(56, 189, 248, 0.1);
    }}
    .stTabs [aria-selected="true"] {{
        background: linear-gradient(135deg, #0284C7 0%, #2563EB 50%, #4F46E5 100%) !important;
        color: #FFFFFF !important;
        box-shadow: 0 6px 16px -4px rgba(37, 99, 235, 0.55);
    }}

    .stButton > button {{
        width: 100%;
        background: linear-gradient(135deg, #06B6D4 0%, #2563EB 50%, #4F46E5 100%);
        background-size: 200% auto;
        color: #FFFFFF !important;
        border: none;
        border-radius: 14px;
        height: 3.2rem;
        font-weight: 800;
        font-size: 0.92rem;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        box-shadow: 0 10px 24px -6px rgba(37, 99, 235, 0.6);
        transition: all 0.25s cubic-bezier(0.25, 0.8, 0.25, 1);
    }}
    .stButton > button:hover {{
        background-position: right center;
        transform: translateY(-2px);
        box-shadow: 0 14px 28px -6px rgba(6, 182, 212, 0.75);
    }}
    .stButton > button:active {{
        transform: scale(0.97) translateY(1px);
        box-shadow: 0 4px 12px -2px rgba(37, 99, 235, 0.8);
    }}

    .model-card {{
        background: {card_bg};
        border-radius: 18px;
        padding: 1.35rem;
        margin-top: 0.8rem;
        margin-bottom: 0.8rem;
        box-shadow: {shadow_card};
        animation: fadeSlideUp 0.45s cubic-bezier(0.16, 1, 0.3, 1);
        transition: transform 0.25s ease;
    }}
    .model-card:hover {{
        transform: translateY(-3px);
    }}
    .border-spam {{
        border: 1px solid rgba(239, 68, 68, 0.45);
        border-top: 5px solid #EF4444;
    }}
    .border-normal {{
        border: 1px solid rgba(16, 185, 129, 0.45);
        border-top: 5px solid #10B981;
    }}
    .model-tag {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.7rem;
        color: {text_muted};
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }}
    .verdict-spam {{
        font-size: 1.3rem;
        font-weight: 800;
        color: #EF4444;
        margin: 0.35rem 0;
        letter-spacing: 0.01em;
    }}
    .verdict-normal {{
        font-size: 1.3rem;
        font-weight: 800;
        color: #10B981;
        margin: 0.35rem 0;
        letter-spacing: 0.01em;
    }}
    .conf-row {{
        display: flex;
        justify-content: space-between;
        font-size: 0.82rem;
        color: {text_muted};
        margin-top: 0.65rem;
        margin-bottom: 0.35rem;
    }}
    .bar-bg {{
        width: 100%;
        height: 9px;
        background: rgba(148, 163, 184, 0.22);
        border-radius: 999px;
        overflow: hidden;
    }}
    .bar-fill-spam {{
        height: 100%;
        background: linear-gradient(90deg, #DC2626, #F87171);
        border-radius: 999px;
        animation: fillProgress 0.85s cubic-bezier(0.16, 1, 0.3, 1);
    }}
    .bar-fill-normal {{
        height: 100%;
        background: linear-gradient(90deg, #059669, #34D399);
        border-radius: 999px;
        animation: fillProgress 0.85s cubic-bezier(0.16, 1, 0.3, 1);
    }}

    .diag-panel {{
        background: {card_bg};
        border: 1px solid {card_border};
        border-radius: 16px;
        padding: 1.2rem 1.3rem;
        margin-top: 0.6rem;
        box-shadow: {shadow_card};
        animation: fadeSlideUp 0.55s ease-out;
    }}
    .diag-title {{
        font-size: 0.76rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: #0284C7;
        margin-bottom: 0.7rem;
    }}
    .code-box {{
        background: {code_bg};
        color: {code_color};
        padding: 0.65rem 0.85rem;
        border-radius: 10px;
        border: 1px solid {card_border};
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.84rem;
        margin-bottom: 0.85rem;
        word-break: break-word;
    }}
    .token-badge {{
        display: inline-block;
        background: {badge_bg};
        border: 1px solid {card_border};
        color: {text_main};
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.76rem;
        font-weight: 600;
        padding: 0.24rem 0.65rem;
        border-radius: 8px;
        margin: 0.15rem 0.25rem 0.15rem 0;
        transition: transform 0.18s ease;
    }}
    .token-badge:hover {{
        transform: scale(1.06);
        border-color: #38BDF8;
    }}
    .alert-diff {{
        background: rgba(245, 158, 11, 0.14);
        border: 1px solid rgba(245, 158, 11, 0.45);
        color: #D97706;
        padding: 0.9rem 1rem;
        border-radius: 14px;
        font-size: 0.85rem;
        margin-top: 0.5rem;
        animation: fadeSlideUp 0.5s ease-out;
    }}
    .footer-credit {{
        text-align: center;
        color: {text_muted};
        font-size: 0.78rem;
        margin-top: 2.5rem;
        padding-top: 1.1rem;
        border-top: 1px solid {card_border};
    }}
    /* Sembunyikan seluruh toolbar, header, footer, dan watermark Streamlit Cloud */
    #MainMenu, footer, header,
    [data-testid="stToolbar"],
    [data-testid="stDecoration"],
    [data-testid="stStatusWidget"],
    [data-testid="manage-app-button"],
    .viewerBadge_container__r5tak,
    .viewerBadge_link__qRIco,
    ._profileContainer_gzau3_53,
    iframe[title="streamlit_badge"] {
        display: none !important;
        visibility: hidden !important;
        opacity: 0 !important;
        pointer-events: none !important;
    }

    /* Kurangi padding atas agar menyatu rapi seperti aplikasi native */
    .block-container {
        padding-top: 1.2rem !important;
        padding-bottom: 1.5rem !important;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# 4. LOAD ARTEFAK MODEL & MESIN OCR (CACHED)
# ==============================================================================
@st.cache_resource
def load_models():
    tfidf = joblib.load("tfidf_vectorizer.pkl")
    svm = joblib.load("model_svm.pkl")
    nb = joblib.load("model_nb.pkl")
    return tfidf, svm, nb

@st.cache_resource
def load_ocr_engine():
    return RapidOCR()

try:
    tfidf, svm_model, nb_model = load_models()
    ocr_engine = load_ocr_engine()
except Exception as e:
    st.error(
        f"Sistem gagal memuat artefak model (.pkl). Pastikan file 'tfidf_vectorizer.pkl', "
        f"'model_svm.pkl', dan 'model_nb.pkl' tersedia pada direktori utama. Detail: {e}"
    )
    st.stop()

# ==============================================================================
# 5. PIPELINE NLP & INFERENSI KOMPARATIF DUAL-MODEL
# ==============================================================================
def bersihkan_teks(teks):
    teks = unicodedata.normalize('NFKD', str(teks)).encode('ascii', 'ignore').decode('utf-8')
    teks = teks.lower()
    kamus_angka = str.maketrans({'4': 'a', '3': 'e', '1': 'i', '0': 'o', '5': 's', '7': 't'})
    teks = teks.translate(kamus_angka)
    teks = re.sub(r'[^a-z0-9\s]', ' ', teks)
    teks = re.sub(r'\s+', ' ', teks).strip()
    return teks

def analisis_komentar(teks_input):
    t_mulai = time.perf_counter()
    teks_bersih = bersihkan_teks(teks_input)
    if not teks_bersih:
        return None
    
    vektor = tfidf.transform([teks_bersih])
    
    # Model 1: Linear SVM
    pred_svm = int(svm_model.predict(vektor)[0])
    skor_margin = float(svm_model.decision_function(vektor)[0])
    prob_spam_svm = 1.0 / (1.0 + np.exp(-skor_margin))
    conf_svm = prob_spam_svm * 100.0 if pred_svm == 1 else (1.0 - prob_spam_svm) * 100.0
    conf_svm = min(max(conf_svm, 50.1), 99.99)
    
    # Model 2: Multinomial Naive Bayes
    pred_nb = int(nb_model.predict(vektor)[0])
    proba_nb = nb_model.predict_proba(vektor)[0]
    conf_nb = float(proba_nb[pred_nb]) * 100.0
    
    # Token Dominan Berdasarkan Kontribusi Bobot Hyperplane SVM
    feature_names = np.array(tfidf.get_feature_names_out())
    coef = svm_model.coef_[0]
    idx_aktif = vektor.nonzero()[1]
    kontribusi = [(feature_names[i], float(vektor[0, i] * coef[i])) for i in idx_aktif]
    kontribusi.sort(key=lambda x: abs(x[1]), reverse=True)
    top_kata = [k[0] for k in kontribusi[:6]]
    
    durasi_ms = (time.perf_counter() - t_mulai) * 1000.0
    
    return {
        "teks_asli": teks_input.strip(),
        "teks_bersih": teks_bersih,
        "pred_svm": pred_svm,
        "conf_svm": conf_svm,
        "skor_margin": skor_margin,
        "pred_nb": pred_nb,
        "conf_nb": conf_nb,
        "top_kata": top_kata,
        "durasi_ms": durasi_ms
    }

def jalankan_efek_komputasi():
    status_box = st.status("Memulai Eksekusi Pipeline Dual-Model...", expanded=True)
    status_box.write("Tahap 1/3: Normalisasi Unicode & Konversi Leetspeak...")
    time.sleep(0.18)
    status_box.write("Tahap 2/3: Transformasi Vektor TF-IDF (10.000 Fitur N-Gram)...")
    time.sleep(0.18)
    status_box.write("Tahap 3/3: Kalkulasi Hyperplane Linear SVM & Probabilitas Naive Bayes...")
    time.sleep(0.18)
    status_box.update(label="Klasifikasi Dual-Model Selesai Dieksekusi", state="complete", expanded=False)

def render_hasil_komparasi(hasil, sumber="Input Teks"):
    st.session_state.history_log.insert(0, {
        "Sumber": sumber,
        "Komentar": hasil["teks_asli"][:55] + ("..." if len(hasil["teks_asli"]) > 55 else ""),
        "Linear SVM": "SPAM JUDOL" if hasil["pred_svm"] == 1 else "NORMAL",
        "Keyakinan SVM": f"{hasil['conf_svm']:.2f}%",
        "Naive Bayes": "SPAM JUDOL" if hasil["pred_nb"] == 1 else "NORMAL",
        "Keyakinan NB": f"{hasil['conf_nb']:.2f}%"
    })

    col1, col2 = st.columns(2)
    
    # Kartu Kiri: Linear SVM
    with col1:
        is_spam_svm = hasil["pred_svm"] == 1
        border_cls = "border-spam" if is_spam_svm else "border-normal"
        verdict_cls = "verdict-spam" if is_spam_svm else "verdict-normal"
        bar_cls = "bar-fill-spam" if is_spam_svm else "bar-fill-normal"
        label_svm = "SPAM JUDI ONLINE" if is_spam_svm else "KOMENTAR NORMAL"
        
        st.markdown(f"""
        <div class="model-card {border_cls}">
            <div class="model-tag">ALGORITMA UTAMA • LINEAR SVM (ACC 99,18%)</div>
            <div class="{verdict_cls}">{label_svm}</div>
            <div class="conf-row">
                <span>Tingkat Keyakinan</span>
                <span class="mono-text"><b>{hasil['conf_svm']:.2f}%</b></span>
            </div>
            <div class="bar-bg">
                <div class="{bar_cls}" style="width: {hasil['conf_svm']:.1f}%;"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Kartu Kanan: Multinomial Naive Bayes
    with col2:
        is_spam_nb = hasil["pred_nb"] == 1
        border_cls_nb = "border-spam" if is_spam_nb else "border-normal"
        verdict_cls_nb = "verdict-spam" if is_spam_nb else "verdict-normal"
        bar_cls_nb = "bar-fill-spam" if is_spam_nb else "bar-fill-normal"
        label_nb = "SPAM JUDI ONLINE" if is_spam_nb else "KOMENTAR NORMAL"
        
        st.markdown(f"""
        <div class="model-card {border_cls_nb}">
            <div class="model-tag">ALGORITMA PEMBANDING • NAIVE BAYES (ACC 98,43%)</div>
            <div class="{verdict_cls_nb}">{label_nb}</div>
            <div class="conf-row">
                <span>Tingkat Keyakinan</span>
                <span class="mono-text"><b>{hasil['conf_nb']:.2f}%</b></span>
            </div>
            <div class="bar-bg">
                <div class="{bar_cls_nb}" style="width: {hasil['conf_nb']:.1f}%;"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    if hasil["pred_svm"] != hasil["pred_nb"]:
        st.markdown("""
        <div class="alert-diff">
            <b>ANALISIS PERBEDAAN MODEL:</b> Kedua algoritma menghasilkan klasifikasi berbeda pada masukan ini. Berdasarkan pengujian 8.909 data uji, keputusan <b>Linear SVM</b> menjadi rujukan utama karena unggul pada presisi hyperplane dan F1-Score (98,43% berbanding 96,97%).
        </div>
        """, unsafe_allow_html=True)

    badges_html = "".join([f'<span class="token-badge">{token}</span>' for token in hasil["top_kata"]]) if hasil["top_kata"] else '<span class="token-badge">Tidak ada token dalam kosakata TF-IDF</span>'
    
    st.markdown(f"""
    <div class="diag-panel">
        <div class="diag-title">DIAGNOSTIK PIPELINE NLP & EKSTRAKSI FITUR ({hasil['durasi_ms']:.2f} ms)</div>
        <div style="font-size: 0.8rem; opacity: 0.8; margin-bottom: 0.3rem;">Teks Setelah Normalisasi & Anti-Leetspeak:</div>
        <div class="code-box">{hasil['teks_bersih']}</div>
        <div style="font-size: 0.8rem; opacity: 0.8; margin-bottom: 0.35rem;">Token N-Gram Paling Berpengaruh:</div>
        <div>{badges_html}</div>
    </div>
    """, unsafe_allow_html=True)

# ==============================================================================
# 6. HERO HEADER & RINGKASAN ARSITEKTUR MODEL
# ==============================================================================
st.markdown("""
<div class="ai-hero">
    <div class="status-pill">DUAL-MODEL CLASSIFICATION ENGINE • ONLINE</div>
    <h1 class="hero-title">JUDOLGUARD AI</h1>
    <p class="hero-subtitle">
        Platform Deteksi Cerdas Komentar Spam Perjudian Daring YouTube berbasis <b>Information Retrieval</b> dengan Komparasi Real-Time <b>Linear Support Vector Machine</b> dan <b>Multinomial Naive Bayes</b>.
    </p>
    <div class="spec-grid">
        <div class="spec-item">
            <div class="spec-label">KORPUS PELATIHAN</div>
            <div class="spec-value">44.542 Komentar</div>
        </div>
        <div class="spec-item">
            <div class="spec-label">VEKTORISASI FITUR</div>
            <div class="spec-value">TF-IDF 10K (1,2-Gram)</div>
        </div>
        <div class="spec-item">
            <div class="spec-label">AKURASI PENGUJIAN</div>
            <div class="spec-value">99,18% SVM | 98,43% NB</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ==============================================================================
# 7. MENU NAVIGASI INTERAKTIF 4 MODUL
# ==============================================================================
menu1, menu2, menu3, menu4 = st.tabs([
    "DETEKTOR TEKS",
    "PEMINDAI CITRA (OCR)",
    "UJI BATCH MASSAL",
    "ARSITEKTUR & METRIK"
])

# --- MENU 1: DETEKTOR TEKS TUNGGAL ---
with menu1:
    st.markdown("<p style='font-size:0.9rem; opacity:0.85; margin-top:0.5rem;'>Masukkan komentar secara langsung atau pilih sampel uji di bawah untuk membandingkan keputusan kedua model:</p>", unsafe_allow_html=True)
    
    contoh_pilihan = st.selectbox(
        "Sampel Uji Cepat:",
        [
            "Input manual pada kolom di bawah",
            "Info slot g4c0r hari ini langsung cek 𝗣𝗨𝗟𝗔𝗨𝟳𝟳𝟳 pasti maxwin bosku",
            "Terima kasih penjelasan struktur data dan algoritmanya sangat mudah dipahami",
            "Modal receh jadi jutawan cuma di bardi4d link di bio ya"
        ],
        label_visibility="collapsed"
    )
    
    default_teks = "" if contoh_pilihan == "Input manual pada kolom di bawah" else contoh_pilihan
    input_teks = st.text_area(
        "Teks Komentar:",
        value=default_teks,
        height=115,
        placeholder="Tempel atau ketik komentar YouTube yang akan diklasifikasikan...",
        label_visibility="collapsed"
    )

    if st.button("JALANKAN KLASIFIKASI DUAL-MODEL", key="btn_teks"):
        if not input_teks.strip():
            st.warning("Silakan masukkan teks komentar terlebih dahulu sebelum menjalankan analisis.")
        else:
            jalankan_efek_komputasi()
            hasil = analisis_komentar(input_teks)
            if hasil:
                render_hasil_komparasi(hasil, sumber="Input Teks")
            else:
                st.warning("Masukan tidak mengandung karakter alfanumerik yang valid untuk diproses.")

    if st.session_state.history_log:
        with st.expander(f"RIWAYAT PENGUJIAN SESI INI ({len(st.session_state.history_log)} DATA)", expanded=False):
            st.dataframe(pd.DataFrame(st.session_state.history_log), width="stretch", hide_index=True)
            if st.button("BERSIHKAN RIWAYAT SESI", key="btn_clear_hist"):
                st.session_state.history_log = []
                st.rerun()

# --- MENU 2: PEMINDAI GAMBAR / KAMERA (OPTICAL CHARACTER RECOGNITION) ---
with menu2:
    st.markdown("<p style='font-size:0.9rem; opacity:0.85; margin-top:0.5rem;'>Ekstraksi teks otomatis dari tangkapan layar (screenshot) atau kamera perangkat menuju mesin klasifikasi dual-model:</p>", unsafe_allow_html=True)
    
    mode_scan = st.radio(
        "Metode Akuisisi Citra:",
        ["Unggah File Tangkapan Layar", "Tangkap Langsung via Kamera Perangkat"],
        horizontal=True
    )

    gambar_input = None
    if mode_scan == "Unggah File Tangkapan Layar":
        gambar_input = st.file_uploader("Format didukung: JPG, JPEG, PNG, WEBP", type=["jpg", "jpeg", "png", "webp"])
    else:
        gambar_input = st.camera_input("Arahkan kamera pada teks komentar yang ingin dipindai")

    if gambar_input is not None:
        img = Image.open(gambar_input)
        st.image(img, caption="Pratinjau Citra Masukan", width="stretch")

        if st.button("EKSTRAK TEKS & JALANKAN DUAL-MODEL", key="btn_ocr"):
            with st.spinner("Menjalankan ekstraksi Optical Character Recognition (OCR)..."):
                img_array = np.array(img.convert("RGB"))
                hasil_scan, _ = ocr_engine(img_array)
                teks_terbaca = " ".join([baris[1] for baris in hasil_scan]).strip() if hasil_scan else ""

                if not teks_terbaca:
                    st.error("Sistem tidak menemukan teks yang dapat dibaca pada citra. Pastikan area tulisan terlihat jelas dan tidak buram.")
                else:
                    jalankan_efek_komputasi()
                    st.markdown("<div style='font-size:0.8rem; opacity:0.8; margin-top:0.5rem;'>Teks Hasil Ekstraksi OCR:</div>", unsafe_allow_html=True)
                    st.text_area("Hasil OCR:", value=teks_terbaca, height=90, label_visibility="collapsed")
                    hasil_ocr = analisis_komentar(teks_terbaca)
                    if hasil_ocr:
                        render_hasil_komparasi(hasil_ocr, sumber="Pemindai OCR")
                    else:
                        st.warning("Karakter hasil ekstraksi tidak mencukupi untuk dianalisis.")

# --- MENU 3: UJI BATCH MASSAL ---
with menu3:
    st.markdown("<p style='font-size:0.9rem; opacity:0.85; margin-top:0.5rem;'>Masukkan beberapa komentar sekaligus (pisahkan setiap komentar dengan baris baru / Enter) untuk menguji pemrosesan massal secara serentak:</p>", unsafe_allow_html=True)
    
    contoh_batch = (
        "Info link g4c0r malam ini langsung cek bio bosku\n"
        "Penjelasan materinya sangat runtut dan mudah dipahami, terima kasih pak\n"
        "Daftar sekarang di situs slot777 bonus member baru 100%\n"
        "Izin bertanya pak untuk pembagian data latih dan uji apakah selalu 80:20?"
    )
    teks_batch = st.text_area("Daftar Komentar Massal:", value=contoh_batch, height=145)

    if st.button("PROSES KLASIFIKASI MASSAL", key="btn_batch"):
        baris_komentar = [b.strip() for b in teks_batch.split("\n") if b.strip()]
        if not baris_komentar:
            st.warning("Masukkan minimal satu baris komentar untuk diuji.")
        else:
            jalankan_efek_komputasi()
            hasil_batch = []
            for idx, kalimat in enumerate(baris_komentar, start=1):
                res = analisis_komentar(kalimat)
                if res:
                    hasil_batch.append({
                        "No": idx,
                        "Komentar Asli": kalimat,
                        "Teks Bersih": res["teks_bersih"],
                        "Prediksi Linear SVM": "SPAM JUDOL" if res["pred_svm"] == 1 else "NORMAL",
                        "Keyakinan SVM": f"{res['conf_svm']:.2f}%",
                        "Prediksi Naive Bayes": "SPAM JUDOL" if res["pred_nb"] == 1 else "NORMAL",
                        "Keyakinan NB": f"{res['conf_nb']:.2f}%"
                    })
            df_batch = pd.DataFrame(hasil_batch)
            st.dataframe(df_batch, width="stretch", hide_index=True)
            
            csv_data = df_batch.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="UNDUH LAPORAN HASIL BATCH (.CSV)",
                data=csv_data,
                file_name="hasil_klasifikasi_batch_judolguard.csv",
                mime="text/csv"
            )

# --- MENU 4: ARSITEKTUR & METRIK EVALUASI RISET ---
with menu4:
    st.markdown("<p style='font-size:0.9rem; opacity:0.85; margin-top:0.5rem;'>Ringkasan komparasi eksperimental pada <b>44.542 dataset komentar YouTube</b> (35.633 Data Latih • 8.909 Data Uji):</p>", unsafe_allow_html=True)
    
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Akurasi SVM", "99,18%", "+0,75% vs NB")
    m2.metric("F1-Score SVM", "98,43%", "+1,46% vs NB")
    m3.metric("Akurasi NB", "98,43%", "Baseline")
    m4.metric("Total Korpus", "44.542", "80:20 Split")

    df_metrik_riset = pd.DataFrame({
        "Metrik Evaluasi (8.909 Data Uji)": [
            "Accuracy Keseluruhan",
            "Precision Kelas Spam",
            "Recall Kelas Spam",
            "F1-Score Kelas Spam",
            "Total Tebakan Benar (Diagonal)",
            "Total Kesalahan (Luar Diagonal)",
            "Waktu Inferensi 8.909 Data"
        ],
        "Linear SVM (C=1.0)": [
            "99,18%",
            "98,84%",
            "98,03%",
            "98,43%",
            "8.836 sampel (6.543 TN + 2.293 TP)",
            "73 sampel (27 FP + 46 FN)",
            "0,0019 detik"
        ],
        "Multinomial Naive Bayes (alpha=1.0)": [
            "98,43%",
            "98,20%",
            "95,77%",
            "96,97%",
            "8.769 sampel (6.529 TN + 2.240 TP)",
            "140 sampel (41 FP + 99 FN)",
            "0,0025 detik"
        ]
    })
    st.dataframe(df_metrik_riset, width="stretch", hide_index=True)

    st.markdown("""
    <div class="diag-panel">
        <div class="diag-title">ALUR PEMROSESAN SISTEM (END-TO-END IR PIPELINE)</div>
        <div style="font-size:0.86rem; line-height:1.7;">
            <b>1. Text Preprocessing:</b> Normalisasi karakter Unicode (NFKD), Case Folding, konversi substitusi angka leetspeak (4, 3, 1, 0, 5, 7), dan penghapusan karakter non-alfanumerik.<br>
            <b>2. Ekstraksi Fitur TF-IDF:</b> Pembobotan Term Frequency-Inverse Document Frequency dengan batas 10.000 fitur teratas pada kombinasi Unigram dan Bigram (1,2-Gram).<br>
            <b>3. Klasifikasi Dual-Model:</b> Komparasi batas keputusan hyperplane maksimal (LinearSVC) melawan probabilitas kondisional fitur (MultinomialNB).
        </div>
    </div>
    """, unsafe_allow_html=True)

# ==============================================================================
# 8. FOOTER KREDIT AKADEMIK
# ==============================================================================
st.markdown("""
<div class="footer-credit">
    <b>JUDOLGUARD AI — SISTEM TEMU KEMBALI INFORMASI</b><br>
    Dikembangkan oleh Muhammad Edric Faustadanendra • Pendidikan Informatika • Universitas Trunojoyo Madura
</div>
""", unsafe_allow_html=True)
