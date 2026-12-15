import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title="Obesity Prediction ML", page_icon="🩺", layout="centered")
MODEL_PATH = Path(__file__).parent / "obesity_rf_model.joblib"

st.markdown("""
<style>
.stApp {background:#f4f7f5}
.hero {background:linear-gradient(120deg,#153d35,#28745c);padding:28px;border-radius:18px;color:white;margin-bottom:20px}
.hero h1 {color:white;margin:0}
.hero p {color:#e0f1e8;margin-bottom:0}
</style>
<div class="hero">
<div style="font-size:12px;letter-spacing:1.5px;text-transform:uppercase">Proyek Teknologi Kedokteran</div>
<h1>Obesity Prediction</h1>
<p>Klasifikasi tingkat obesitas menggunakan Random Forest dan data antropometri.</p>
</div>
""", unsafe_allow_html=True)

if not MODEL_PATH.exists():
    st.warning("Model belum tersedia. Jalankan train_model.py terlebih dahulu.")
    st.code("pip install -r requirements.txt\npython train_model.py\nstreamlit run app.py", language="bash")
    st.stop()

bundle = joblib.load(MODEL_PATH)
model, metrics, class_labels = bundle["model"], bundle["metrics"], bundle["class_labels"]

st.subheader("Masukkan data antropometri")
with st.form("prediction_form"):
    name = st.text_input("Nama pengguna", placeholder="Masukkan nama (opsional)")
    c1, c2 = st.columns(2)
    with c1:
        age = st.number_input("Usia (tahun)", min_value=18, max_value=100, value=21)
        gender = st.selectbox("Jenis kelamin", ["Male", "Female"])
    with c2:
        height_cm = st.number_input("Tinggi badan (cm)", min_value=100.0, max_value=230.0, value=170.0, step=0.5)
        weight = st.number_input("Berat badan (kg)", min_value=25.0, max_value=250.0, value=70.0, step=0.5)
    submitted = st.form_submit_button("Prediksi tingkat obesitas", use_container_width=True)

if submitted:
    row = pd.DataFrame([{"Gender": gender, "Age": float(age),
                         "Height": float(height_cm) / 100.0, "Weight": float(weight)}])
    prediction = model.predict(row)[0]
    probabilities = model.predict_proba(row)[0]
    confidence = float(probabilities.max()) * 100
    bmi = float(weight) / ((float(height_cm) / 100) ** 2)

    st.divider()
    st.subheader(f"Hasil analisis: {name.strip()}" if name.strip() else "Hasil analisis")
    st.success(f"Kategori yang diprediksi: **{prediction.replace('_', ' ')}**")
    st.metric("IMT hasil perhitungan", f"{bmi:.1f} kg/m²")
    st.metric("Probabilitas tertinggi model", f"{confidence:.1f}%")
    st.caption("Probabilitas model bukan probabilitas klinis terkalibrasi dan bukan ukuran kepastian diagnosis.")
    with st.expander("Lihat probabilitas setiap kelas"):
        probs = pd.DataFrame({
            "Kategori": [x.replace("_", " ") for x in class_labels],
            "Probabilitas model (%)": [round(float(p)*100, 2) for p in probabilities]
        })
        st.dataframe(probs.sort_values("Probabilitas model (%)", ascending=False),
                     hide_index=True, use_container_width=True)

st.divider()
st.subheader("Evaluasi model")
c1, c2, c3 = st.columns(3)
c1.metric("Accuracy", f"{metrics['accuracy']*100:.1f}%")
c2.metric("Macro F1-score", f"{metrics['macro_f1']:.3f}")
c3.metric("Data uji", str(metrics["test_size"]))
with st.expander("Lihat laporan klasifikasi"):
    st.text(metrics["classification_report"])

st.info("Batasan: Dataset sumber berasal dari individu di Meksiko, Peru, dan Kolombia, bukan sampel representatif Indonesia. Target kelas berkaitan erat dengan IMT yang dihitung dari tinggi dan berat badan. Model ini merupakan demonstrasi klasifikasi dataset, bukan prediksi risiko obesitas di masa depan, alat diagnosis, atau alat skrining klinis tervalidasi.")
st.caption("Dataset: UCI Machine Learning Repository, Estimation of Obesity Levels (DOI: 10.24432/C5H31Z).")
