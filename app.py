import re
import math
import time
from collections import Counter
from urllib.parse import urlparse

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st
import tldextract
import matplotlib.pyplot as plt


st.set_page_config(
    page_title="Deteksi URL Phishing (ML + XAI)",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


tld_extractor = tldextract.TLDExtract(suffix_list_urls=())

SHORTENING_SERVICES = {
    'bit.ly', 'goo.gl', 'tinyurl.com', 't.co', 'ow.ly', 'is.gd', 'buff.ly',
    'adf.ly', 'bit.do', 'mcaf.ee', 'su.pr', 'shorte.st', 'tiny.cc', 's.id',
    'cutt.ly', 'rb.gy', 'rebrand.ly', 'shorturl.at'
}

SUSPICIOUS_WORDS = [
    'login', 'signin', 'sign-in', 'verify', 'verification', 'account', 'update',
    'secure', 'security', 'banking', 'bank', 'confirm', 'paypal', 'ebay',
    'admin', 'webscr', 'cmd', 'free', 'bonus', 'support', 'service', 'auth',
    'wallet', 'password', 'credential', 'billing', 'invoice', 'recover',
    'hadiah', 'klaim', 'promo', 'resmi'
]

SUSPICIOUS_TLDS = {
    'xyz', 'top', 'tk', 'ml', 'ga', 'cf', 'gq', 'pw', 'cc', 'club',
    'buzz', 'work', 'click', 'link', 'zip', 'mov', 'icu', 'online',
    'site', 'bid', 'stream', 'info', 'biz', 'name', 'su'
}

FREE_HOSTING_DOMAINS = {
    'pages.dev', 'vercel.app', 'netlify.app', 'firebaseapp.com', 'web.app',
    'workers.dev', 'blogspot.com', 'wordpress.com', 'weebly.com', 'wixsite.com',
    'github.io', 'gitlab.io', 'pantheonsite.io', 'appspot.com', 'herokuapp.com',
    '000webhostapp.com', 'ddns.net', 'ddns.name', 'ddnsking.com', 'duckdns.org',
    'azurewebsites.net', 'xsph.ru', 'lima-city.de', 'trycloudflare.com', 'ngrok.io'
}

FREE_HOSTING_SUBPATHS = (
    'sites.google.com', 'storage.googleapis.com', 'firebasestorage.googleapis.com'
)

IP_PATTERN = re.compile(
    r'^(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)$'
)

FEATURE_LABELS_ID = {
    'url_length': 'Panjang Total URL',
    'hostname_length': 'Panjang Nama Domain',
    'subdomain_length': 'Panjang Subdomain',
    'path_length': 'Panjang Path Halaman',
    'query_length': 'Panjang Parameter Query',
    'subdomain_count': 'Jumlah Subdomain',
    'path_depth': 'Kedalaman Direktori Path',
    'effective_dots': 'Jumlah Titik Efektif (.)',
    'hostname_hyphens': 'Jumlah Tanda Strip (-) di Domain',
    'path_hyphens': 'Jumlah Tanda Strip (-) di Path',
    'count_underscores': 'Jumlah Underscore (_)',
    'count_slashes': 'Jumlah Garis Miring (/)',
    'count_question': 'Jumlah Tanda Tanya (?)',
    'count_equal': 'Jumlah Tanda Sama Dengan (=)',
    'count_at': 'Jumlah Simbol @',
    'count_percent': 'Jumlah Simbol Persen (%)',
    'digit_count': 'Total Karakter Angka',
    'hostname_digits': 'Jumlah Angka di Domain',
    'digit_ratio': 'Rasio Angka dalam URL',
    'letter_ratio': 'Rasio Huruf dalam URL',
    'has_ip_address': 'Menggunakan Alamat IP Mentah',
    'is_shortened': 'Menggunakan Pemendek URL',
    'is_free_hosting': 'Menggunakan Hosting Gratis/PaaS',
    'suspicious_word_count': 'Jumlah Kata Sensitif/Phishing',
    'suspicious_tld': 'Ekstensi Domain (TLD) Berisiko',
    'url_entropy': 'Entropi (Keacakan) URL',
    'hostname_entropy': 'Entropi (Keacakan) Domain',
    'subdomain_entropy': 'Entropi (Keacakan) Subdomain'
}

def normalize_url_v2(url: str) -> str:
    u = str(url).strip()
    u = re.sub(r'^https?://', '', u, flags=re.IGNORECASE)
    u = re.sub(r'^www\.', '', u, flags=re.IGNORECASE)
    u = u.rstrip('/')
    return u

def calculate_shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())

def extract_lexical_features_v2(url: str) -> tuple[dict, dict]:
    u = normalize_url_v2(url)
    u_lower = u.lower()

    try:
        parsed = urlparse('http://' + u)
        hostname = (parsed.hostname or '').lower()
        path = parsed.path or ''
        query = parsed.query or ''
    except Exception:
        hostname, path, query = '', '', ''

    ext = tld_extractor(hostname)
    subdomain = ext.subdomain
    registered_domain = f"{ext.domain}.{ext.suffix}" if ext.suffix else ext.domain
    tld = ext.suffix.split('.')[-1] if ext.suffix else ''
    tld_dots = ext.suffix.count('.') if ext.suffix else 0

    url_len = len(u)
    digit_count = sum(c.isdigit() for c in u)
    letter_count = sum(c.isalpha() for c in u)
    hostname_digits = sum(c.isdigit() for c in hostname)

    sub_parts = [s for s in subdomain.split('.') if s]
    subdomain_count = len(sub_parts)
    path_parts = [p for p in path.split('/') if p]
    path_depth = len(path_parts)

    is_free_host = 1 if (
        (registered_domain in FREE_HOSTING_DOMAINS and len(subdomain) > 0)
        or any(hostname == h or hostname.endswith('.' + h) for h in FREE_HOSTING_SUBPATHS)
    ) else 0

    matched_words = [w for w in SUSPICIOUS_WORDS if w in u_lower]

    features = {
        'url_length': url_len,
        'hostname_length': len(hostname),
        'subdomain_length': len(subdomain),
        'path_length': len(path),
        'query_length': len(query),
        'subdomain_count': subdomain_count,
        'path_depth': path_depth,
        'effective_dots': max(0, u.count('.') - tld_dots),
        'hostname_hyphens': hostname.count('-'),
        'path_hyphens': path.count('-'),
        'count_underscores': u.count('_'),
        'count_slashes': u.count('/'),
        'count_question': u.count('?'),
        'count_equal': u.count('='),
        'count_at': u.count('@'),
        'count_percent': u.count('%'),
        'digit_count': digit_count,
        'hostname_digits': hostname_digits,
        'digit_ratio': digit_count / url_len if url_len > 0 else 0.0,
        'letter_ratio': letter_count / url_len if url_len > 0 else 0.0,
        'has_ip_address': 1 if IP_PATTERN.match(hostname) else 0,
        'is_shortened': 1 if registered_domain in SHORTENING_SERVICES else 0,
        'is_free_hosting': is_free_host,
        'suspicious_word_count': len(matched_words),
        'suspicious_tld': 1 if tld in SUSPICIOUS_TLDS else 0,
        'url_entropy': calculate_shannon_entropy(u),
        'hostname_entropy': calculate_shannon_entropy(hostname),
        'subdomain_entropy': calculate_shannon_entropy(subdomain)
    }

    anatomy = {
        'URL Ternormalisasi': u,
        'Hostname': hostname or '-',
        'Subdomain': subdomain or '-',
        'Domain Utama': registered_domain or '-',
        'TLD / Ekstensi': f".{ext.suffix}" if ext.suffix else '-',
        'Kata Sensitif Terdeteksi': ', '.join(matched_words) if matched_words else 'Tidak ada'
    }
    return features, anatomy


@st.cache_resource
def load_bundle(path: str):
    try:
        return joblib.load(path)
    except FileNotFoundError:
        st.error(f"File model '{path}' tidak ditemukan. Pastikan berada di folder yang sama dengan app.py.")
        return None
    except Exception as e:
        st.error(f"Gagal memuat model: {e}")
        return None

@st.cache_resource
def load_shap_explainer(_model):
    return shap.TreeExplainer(_model)

BUNDLE_PATH = 'phishing_lgbm_v2_bundle.joblib'
bundle = load_bundle(BUNDLE_PATH)

if bundle is None:
    st.stop()

model = bundle['model']
threshold = bundle['threshold']
feature_names = bundle['feature_names']
explainer = load_shap_explainer(model)


st.sidebar.title("🛡️ Info Sistem")
st.sidebar.markdown("""
Aplikasi ini mendeteksi potensi **URL Phishing** secara *real-time* menggunakan pendekatan **Pure Lexical Feature Extraction** (tanpa membuka link tujuan, sehingga 100% aman).
""")
st.sidebar.divider()
st.sidebar.markdown(f"""
**Spesifikasi Model:**
- **Algoritma:** LightGBM (Tuned)
- **Jumlah Fitur:** {len(feature_names)} Fitur Leksikal
- **Decision Threshold:** `{threshold:.2f}`
- **Interpretabilitas:** SHAP (*TreeExplainer*)
""")
st.sidebar.divider()
st.sidebar.warning(
    "**Disclaimer:** Sistem ini berfungsi sebagai alat bantu *pre-screening* dini. "
    "Tetap verifikasi keaslian tautan sebelum memasukkan data sensitif atau kata sandi."
)


st.title("🛡️ Sistem Deteksi URL Phishing Berbasis Machine Learning & Explainable AI")
st.caption("Analisis struktur leksikal URL secara aman dan real-time dengan interpretasi transparansi SHAP.")

tab1, tab2 = st.tabs(["🔍 Cek URL Tunggal (+ Penjelasan SHAP)", "📂 Cek Massal (Upload CSV)"])


with tab1:
    st.subheader("Masukkan URL untuk Dianalisis")

    if 'url_input_val' not in st.session_state:
        st.session_state['url_input_val'] = ""

    # Tombol contoh cepat untuk demo sidang
    st.write("Atau coba contoh cepat:")
    c_ex1, c_ex2, c_ex3, c_ex4 = st.columns(4)
    if c_ex1.button("✅ Gunadarma (Aman)", use_container_width=True):
        st.session_state['url_input_val'] = "https://www.gunadarma.ac.id/"
    if c_ex2.button("✅ BCA (Aman)", use_container_width=True):
        st.session_state['url_input_val'] = "https://www.bca.co.id/id/individu"
    if c_ex3.button("🚨 Phishing Bank", use_container_width=True):
        st.session_state['url_input_val'] = "http://verifikasi-akun-bca.login-secure.xyz/update?token=8a9f2k1m9p0x"
    if c_ex4.button("🚨 Phishing Cloud", use_container_width=True):
        st.session_state['url_input_val'] = "https://mavkori-zermuko-dazvani.pages.dev/"

    url_input = st.text_input(
        "Tempelkan (paste) URL di sini:",
        value=st.session_state['url_input_val'],
        placeholder="Contoh: https://www.tokopedia.com/elektronik/laptop"
    )

    analyze_btn = st.button("🔍 Analisis URL Sekarang", type="primary")

    if analyze_btn:
        if not url_input.strip():
            st.warning("Mohon masukkan URL terlebih dahulu.")
        else:
            t_start = time.perf_counter()

            # Ekstraksi fitur & prediksi
            features, anatomy = extract_lexical_features_v2(url_input)
            df_input = pd.DataFrame([features])[feature_names]

            prob_phish = float(model.predict_proba(df_input)[0, 1])
            prob_safe = 1.0 - prob_phish
            is_phishing = prob_phish >= threshold

            # Hitung nilai SHAP lokal untuk 1 URL ini
            shap_exp = explainer(df_input)
            if len(shap_exp.shape) == 3:
                shap_vals = shap_exp.values[0, :, 1]
            else:
                shap_vals = shap_exp.values[0]

            elapsed_ms = (time.perf_counter() - t_start) * 1000

            st.divider()

            # --- Banner Hasil Utama ---
            if is_phishing:
                st.error("⚠️ **TERDETEKSI BERBAHAYA (PHISHING)** — Jangan klik atau masukkan data pribadi pada tautan ini!")
            else:
                st.success("✅ **TERDETEKSI AMAN (LEGITIMATE)** — Tidak ditemukan pola struktural phishing yang signifikan.")

            m1, m2, m3 = st.columns(3)
            m1.metric("Probabilitas Phishing", f"{prob_phish:.2%}")
            m2.metric("Probabilitas Aman", f"{prob_safe:.2%}")
            m3.metric("Waktu Analisis + SHAP", f"{elapsed_ms:.1f} ms")

            # --- Penjelasan Explainable AI (SHAP) ---
            st.divider()
            st.subheader("🧠 Penjelasan Keputusan Model (Explainable AI - SHAP)")

            shap_df = pd.DataFrame({
                'Fitur': feature_names,
                'Label': [FEATURE_LABELS_ID.get(f, f) for f in feature_names],
                'Nilai': [df_input.iloc[0][f] for f in feature_names],
                'SHAP': shap_vals,
                'Abs_SHAP': np.abs(shap_vals)
            }).sort_values(by='Abs_SHAP', ascending=False)

            col_chart, col_text = st.columns([1.3, 1])

            with col_chart:
                top_10 = shap_df.head(10).iloc[::-1]  # Balik urutan agar tertinggi di atas
                fig, ax = plt.subplots(figsize=(8, 5))
                colors = ['#E63946' if v > 0 else '#2A9D8F' for v in top_10['SHAP']]
                y_labels = [
                    f"{row['Label']} ({row['Nilai']:.2f})" if isinstance(row['Nilai'], float)
                    else f"{row['Label']} ({int(row['Nilai'])})"
                    for _, row in top_10.iterrows()
                ]
                ax.barh(y_labels, top_10['SHAP'], color=colors)
                ax.axvline(0, color='black', linewidth=0.9, linestyle='--')
                ax.set_xlabel("Kontribusi SHAP (Merah = Mendorong Phishing | Hijau = Mendorong Aman)", fontsize=9)
                ax.set_title("10 Faktor Terbesar yang Mempengaruhi Prediksi URL Ini", fontsize=11, fontweight='bold')
                ax.grid(axis='x', alpha=0.3)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            with col_text:
                st.markdown("**🔴 Faktor Pemicu Risiko Phishing:**")
                risk_factors = shap_df[shap_df['SHAP'] > 0.05].head(5)
                if len(risk_factors) == 0:
                    st.write("- Tidak ada faktor risiko dominan.")
                else:
                    for _, r in risk_factors.iterrows():
                        val_str = f"{r['Nilai']:.2f}" if isinstance(r['Nilai'], float) else f"{int(r['Nilai'])}"
                        st.markdown(f"- **{r['Label']}** (`{val_str}`) $\\rightarrow$ `+{r['SHAP']:.2f}`")

                st.markdown("")
                st.markdown("**🟢 Faktor Pendukung Keamanan:**")
                safe_factors = shap_df[shap_df['SHAP'] < -0.05].head(5)
                if len(safe_factors) == 0:
                    st.write("- Tidak ada faktor keamanan dominan.")
                else:
                    for _, r in safe_factors.iterrows():
                        val_str = f"{r['Nilai']:.2f}" if isinstance(r['Nilai'], float) else f"{int(r['Nilai'])}"
                        st.markdown(f"- **{r['Label']}** (`{val_str}`) $\\rightarrow$ `{r['SHAP']:.2f}`")

            # --- Bedah Anatomi & Detail 28 Fitur ---
            st.divider()
            with st.expander("🔬 Lihat Detail Bedah Anatomi URL & 28 Fitur Leksikal"):
                st.markdown("**Anatomi Dasar URL:**")
                st.table(pd.DataFrame(list(anatomy.items()), columns=['Komponen', 'Hasil Ekstraksi']))
                st.markdown("**Nilai 28 Fitur Leksikal:**")
                feat_display = pd.DataFrame({
                    'Nama Fitur': feature_names,
                    'Deskripsi': [FEATURE_LABELS_ID.get(f, f) for f in feature_names],
                    'Nilai': [round(df_input.iloc[0][f], 4) if isinstance(df_input.iloc[0][f], float) else int(df_input.iloc[0][f]) for f in feature_names]
                })
                st.dataframe(feat_display, use_container_width=True, hide_index=True)


with tab2:
    st.subheader("Analisis Banyak URL Sekaligus (Batch CSV)")
    st.write("Unggah file `.csv` yang memiliki kolom bernama **`url`** (atau **`URL`**).")

    uploaded_file = st.file_uploader("Pilih file CSV", type=["csv"])

    if uploaded_file is not None:
        df_up = pd.read_csv(uploaded_file)
        url_cols = [c for c in df_up.columns if c.lower() == 'url']

        if not url_cols:
            st.error("File CSV tidak memiliki kolom 'url' atau 'URL'. Mohon periksa kembali file Anda.")
        else:
            col_name = url_cols[0]
            st.info(f"Ditemukan **{len(df_up):,} URL** pada kolom `{col_name}`.")

            if st.button("🚀 Mulai Scan Massal", type="primary"):
                with st.spinner("Sedang mengekstrak fitur dan memprediksi seluruh URL..."):
                    t0 = time.perf_counter()
                    feats_batch = [extract_lexical_features_v2(u)[0] for u in df_up[col_name]]
                    X_batch = pd.DataFrame(feats_batch)[feature_names]
                    probs = model.predict_proba(X_batch)[:, 1]
                    preds = (probs >= threshold).astype(int)
                    elapsed_s = time.perf_counter() - t0

                df_out = pd.DataFrame({
                    'URL': df_up[col_name],
                    'Status': np.where(preds == 1, 'PHISHING', 'AMAN'),
                    'Probabilitas_Phishing (%)': np.round(probs * 100, 2)
                })

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Total URL", f"{len(df_out):,}")
                c2.metric("Terdeteksi Phishing", f"{(preds == 1).sum():,}")
                c3.metric("Terdeteksi Aman", f"{(preds == 0).sum():,}")
                c4.metric("Total Waktu", f"{elapsed_s:.2f} detik")

                st.dataframe(df_out, use_container_width=True)

                csv_bytes = df_out.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="⬇️ Unduh Hasil Analisis (.csv)",
                    data=csv_bytes,
                    file_name="hasil_deteksi_phishing.csv",
                    mime="text/csv"
                )
