import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from datetime import datetime

# ---------------------------------------------------------
# KONFIGURASI
# ---------------------------------------------------------
st.set_page_config(
    page_title="Obesity Intelligence",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_PATH = Path(__file__).parent / "obesity_rf_model.joblib"

st.markdown("""
<style>
    .stApp { background: #f5f8f7; }
    .hero {
        background: linear-gradient(120deg, #123b34, #24765d);
        padding: 28px 30px; border-radius: 18px; color: white;
        margin-bottom: 18px;
    }
    .hero h1 { color: white; margin: 0; font-size: 2.1rem; }
    .hero p { color: #e2f2eb; margin: 7px 0 0 0; }
    div[data-testid="stMetric"] {
        background: white; border: 1px solid #e4ebe7;
        padding: 14px; border-radius: 12px;
    }
    .small-note { color: #60736b; font-size: 0.88rem; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# HEADER
# ---------------------------------------------------------
st.markdown("""
<div class="hero">
  <div style="font-size:12px;letter-spacing:1.8px;text-transform:uppercase">
    Teknologi Kedokteran • Machine Learning
  </div>
  <h1>Obesity Intelligence</h1>
  <p>Platform edukasi dan klasifikasi tingkat obesitas berbasis data antropometri.</p>
</div>
""", unsafe_allow_html=True)

if not MODEL_PATH.exists():
    st.error("File model obesity_rf_model.joblib tidak ditemukan.")
    st.info("Pastikan file model berada satu folder dengan app.py.")
    st.stop()

@st.cache_resource
def load_model(path):
    return joblib.load(path)

try:
    bundle = load_model(str(MODEL_PATH))
    model = bundle["model"]
    metrics = bundle["metrics"]
    class_labels = bundle["class_labels"]
except Exception as exc:
    st.error(f"Model gagal dimuat: {exc}")
    st.stop()

if "history" not in st.session_state:
    st.session_state.history = []

# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------
with st.sidebar:
    st.title("🩺 Obesity Intelligence")
    st.caption("Versi pengembangan prototipe")
    st.divider()
    st.markdown("**Navigasi**")
    st.markdown("- Analisis antropometri")
    st.markdown("- Riwayat sesi")
    st.markdown("- Edukasi")
    st.markdown("- Informasi model")
    st.divider()
    st.warning(
        "Aplikasi ini merupakan prototipe edukasi. "
        "Hasil model bukan diagnosis, bukan prediksi kejadian obesitas di masa depan, "
        "dan tidak digunakan untuk menentukan terapi."
    )

# ---------------------------------------------------------
# TABS
# ---------------------------------------------------------
tab_analysis, tab_history, tab_education, tab_model = st.tabs([
    "🧮 Analisis Antropometri",
    "🗂️ Riwayat Sesi",
    "📚 Edukasi",
    "🤖 Informasi Model"
])

# ---------------------------------------------------------
# TAB 1: ANALISIS
# ---------------------------------------------------------
with tab_analysis:
    st.subheader("Masukkan data individu")
    st.caption("Seluruh kolom bertanda * diperlukan untuk menjalankan klasifikasi.")

    with st.form("prediction_form", clear_on_submit=False):
        col1, col2 = st.columns(2)
        with col1:
            name = st.text_input("Nama / kode responden", placeholder="Contoh: Responden 001")
            age = st.number_input("Usia (tahun)", min_value=18, max_value=100, value=21, step=1)
            gender = st.selectbox("Jenis kelamin", ["Male", "Female"])
        with col2:
            height_cm = st.number_input(
                "Tinggi badan (cm)", min_value=100.0, max_value=230.0,
                value=170.0, step=0.5
            )
            weight_kg = st.number_input(
                "Berat badan (kg)", min_value=25.0, max_value=250.0,
                value=70.0, step=0.5
            )
        submitted = st.form_submit_button(
            "🔍 Analisis tingkat obesitas", use_container_width=True, type="primary"
        )

    if submitted:
        if height_cm <= 0 or weight_kg <= 0:
            st.error("Tinggi dan berat badan harus lebih dari nol.")
        else:
            input_df = pd.DataFrame([{
                "Gender": gender,
                "Age": float(age),
                "Height": float(height_cm) / 100.0,
                "Weight": float(weight_kg)
            }])

            try:
                prediction = str(model.predict(input_df)[0])
                probabilities = model.predict_proba(input_df)[0]
                bmi = float(weight_kg) / ((float(height_cm) / 100.0) ** 2)
                probability_df = pd.DataFrame({
                    "Kategori": [str(x).replace("_", " ") for x in class_labels],
                    "Probabilitas model (%)": [float(p) * 100 for p in probabilities]
                }).sort_values("Probabilitas model (%)", ascending=False)

                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                result = {
                    "Waktu": timestamp,
                    "Nama/kode": name.strip() if name.strip() else "Tidak diisi",
                    "Usia": int(age),
                    "Jenis kelamin": gender,
                    "Tinggi (cm)": float(height_cm),
                    "Berat (kg)": float(weight_kg),
                    "IMT (kg/m²)": round(bmi, 2),
                    "Kategori model": prediction.replace("_", " "),
                    "Probabilitas tertinggi (%)": round(float(max(probabilities)) * 100, 2)
                }
                st.session_state.latest_result = result
                st.session_state.latest_probabilities = probability_df
                st.session_state.history.insert(0, result)

            except Exception as exc:
                st.error(f"Prediksi gagal dilakukan: {exc}")

    if "latest_result" in st.session_state:
        result = st.session_state.latest_result
        probs = st.session_state.latest_probabilities

        st.divider()
        st.subheader("Hasil analisis")
        st.success(f"Kategori dengan probabilitas model tertinggi: **{result['Kategori model']}**")

        m1, m2, m3 = st.columns(3)
        m1.metric("Indeks Massa Tubuh", f"{result['IMT (kg/m²)']:.2f} kg/m²")
        m2.metric("Klasifikasi model", result["Kategori model"])
        m3.metric("Probabilitas tertinggi", f"{result['Probabilitas tertinggi (%)']:.1f}%")

        # Kategori IMT dewasa WHO; ditampilkan sebagai indikator antropometri terpisah.
        bmi = result["IMT (kg/m²)"]
        if bmi < 18.5:
            bmi_label = "Berat badan kurang"
        elif bmi < 25:
            bmi_label = "Rentang normal"
        elif bmi < 30:
            bmi_label = "Berat badan berlebih"
        else:
            bmi_label = "Obesitas menurut ambang IMT WHO"
        st.info(
            f"Interpretasi IMT dewasa (WHO): **{bmi_label}**. "
            "Interpretasi IMT ini terpisah dari kategori yang diprediksi model."
        )

        left, right = st.columns([1.2, 1])
        with left:
            st.markdown("**Distribusi probabilitas keluaran model**")
            chart_data = probs.set_index("Kategori")
            st.bar_chart(chart_data, use_container_width=True)
        with right:
            st.markdown("**Rincian probabilitas**")
            display_probs = probs.copy()
            display_probs["Probabilitas model (%)"] = display_probs[
                "Probabilitas model (%)"
            ].map(lambda x: f"{x:.2f}%")
            st.dataframe(display_probs, hide_index=True, use_container_width=True)

        st.caption(
            "Probabilitas merupakan keluaran model untuk masing-masing kelas. "
            "Nilai ini bukan probabilitas klinis individual dan belum tentu terkalibrasi."
        )

        report_text = (
            "LAPORAN HASIL KLASIFIKASI OBESITAS\n"
            "Obesity Intelligence — Prototipe edukasi\n\n"
            + "\n".join([f"{k}: {v}" for k, v in result.items()])
            + "\n\nRincian probabilitas model:\n"
            + probs.to_string(index=False)
            + "\n\nCatatan: Hasil bukan diagnosis atau prediksi kejadian obesitas di masa depan."
        )
        st.download_button(
            "⬇️ Unduh ringkasan hasil (.txt)",
            data=report_text.encode("utf-8"),
            file_name="laporan_obesity_intelligence.txt",
            mime="text/plain"
        )

# ---------------------------------------------------------
# TAB 2: RIWAYAT SESI
# ---------------------------------------------------------
with tab_history:
    st.subheader("Riwayat pemeriksaan pada sesi ini")
    st.caption(
        "Riwayat disimpan sementara selama sesi aplikasi aktif. "
        "Riwayat tidak menjadi rekam medis permanen."
    )
    if st.session_state.history:
        history_df = pd.DataFrame(st.session_state.history)
        st.dataframe(history_df, use_container_width=True, hide_index=True)
        csv_data = history_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "⬇️ Unduh riwayat (.csv)",
            data=csv_data,
            file_name="riwayat_obesity_intelligence.csv",
            mime="text/csv"
        )
        if st.button("Hapus riwayat sesi", type="secondary"):
            st.session_state.history = []
            st.rerun()
    else:
        st.info("Belum ada hasil analisis pada sesi ini. Lakukan analisis terlebih dahulu.")

# ---------------------------------------------------------
# TAB 3: EDUKASI
# ---------------------------------------------------------
with tab_education:
    st.subheader("Edukasi antropometri dan obesitas")
    st.markdown("""
**Apa itu Indeks Massa Tubuh (IMT)?**

IMT adalah hasil perbandingan berat badan dalam kilogram dengan kuadrat tinggi badan dalam meter.

\[
IMT = \\frac{Berat\\ badan\\ (kg)}{Tinggi\\ badan\\ (m)^2}
\]

**Kategori IMT dewasa menurut klasifikasi WHO:**

| IMT (kg/m²) | Kategori |
|---:|---|
| < 18,5 | Berat badan kurang |
| 18,5–24,9 | Rentang normal |
| 25,0–29,9 | Berat badan berlebih |
| ≥ 30,0 | Obesitas |

IMT merupakan alat skrining antropometri sederhana. IMT tidak mengukur lemak tubuh secara langsung dan perlu diinterpretasikan sesuai konteks individu.
""")
    st.markdown("**Pesan kesehatan**")
    st.write(
        "Pola makan seimbang, aktivitas fisik teratur, tidur cukup, dan pemeriksaan "
        "kesehatan berkala merupakan bagian dari upaya menjaga kesehatan. "
        "Konsultasikan hasil pengukuran yang mengkhawatirkan kepada tenaga kesehatan."
    )

# ---------------------------------------------------------
# TAB 4: INFORMASI MODEL
# ---------------------------------------------------------
with tab_model:
    st.subheader("Performa model pada data pengujian")
    c1, c2, c3 = st.columns(3)
    c1.metric("Accuracy", f"{metrics.get('accuracy', 0) * 100:.2f}%")
    c2.metric("Macro F1-score", f"{metrics.get('macro_f1', 0):.4f}")
    c3.metric("Jumlah data uji", str(metrics.get("test_size", "-")))

    st.markdown("**Metode yang digunakan**")
    st.write("""
- Algoritma: Random Forest Classifier.
- Jumlah pohon keputusan: 300.
- Fitur model: jenis kelamin, usia, tinggi badan, dan berat badan.
- Target: tujuh kategori `NObeyesdad`.
- Pembagian data: 80% pelatihan dan 20% pengujian secara stratified.
""")

    # Feature importance dari classifier di dalam pipeline.
    try:
        classifier = model.named_steps["classifier"]
        preprocessor = model.named_steps["preprocess"]
        feature_names = preprocessor.get_feature_names_out()
        importance_values = classifier.feature_importances_
        importance_df = pd.DataFrame({
            "Fitur": feature_names,
            "Feature importance": importance_values
        }).sort_values("Feature importance", ascending=False)
        st.markdown("**Feature importance**")
        st.bar_chart(importance_df.set_index("Fitur"), use_container_width=True)
        st.caption(
            "Feature importance menunjukkan kontribusi relatif fitur dalam model, "
            "bukan hubungan sebab-akibat."
        )
    except Exception:
        st.info("Feature importance belum dapat ditampilkan dari file model ini.")

    with st.expander("Lihat classification report"):
        st.text(metrics.get("classification_report", "Laporan klasifikasi tidak tersedia."))

    st.markdown("**Keterbatasan dan interpretasi**")
    st.warning("""
Dataset pengembangan berasal dari individu di Meksiko, Peru, dan Kolombia, bukan sampel
representatif Indonesia. Label target berkaitan erat dengan IMT dari tinggi dan berat
badan. Karena itu, model terutama mengklasifikasikan pola pada dataset dan bukan
memprediksi kejadian obesitas di masa depan. Hasil tidak boleh digunakan untuk diagnosis,
keputusan terapi, atau skrining klinis tervalidasi. Validasi eksternal menggunakan data
populasi yang sesuai diperlukan sebelum penggunaan klinis.
""")
    st.caption(
        "Sumber dataset: UCI Machine Learning Repository, Estimation of Obesity Levels "
        "(Dataset ID 544; DOI: 10.24432/C5H31Z)."
    )

st.divider()
st.caption(
    "Obesity Intelligence • Prototipe proyek Teknologi Kedokteran. "
    "Jangan masukkan identitas sensitif atau data pribadi pasien."
)
