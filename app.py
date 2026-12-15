import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from datetime import datetime
from io import BytesIO

st.set_page_config(
    page_title="Obesity Intelligence",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_PATH = Path(__file__).parent / "obesity_rf_model.joblib"

# -------------------- THEME --------------------
st.markdown("""
<style>
:root {
    --sage: #718875;
    --sage-dark: #526B58;
    --sage-light: #E5ECE3;
    --cream: #F7F6F0;
    --ink: #303A34;
    --muted: #758078;
    --line: #E4E8DF;
}
.stApp { background: var(--cream); color: var(--ink); }
[data-testid="stSidebar"] {
    background: #E7EDE4;
    border-right: 1px solid #D8E1D6;
}
[data-testid="stSidebar"] * { color: #303A34; }
.oi-brand {
    padding: 8px 2px 18px 2px;
}
.oi-brand-mark {
    display:inline-flex; align-items:center; justify-content:center;
    width:42px; height:42px; border-radius:13px;
    background:#718875; color:white; font-size:22px; margin-bottom:10px;
}
.oi-brand-name { font-size:19px; font-weight:750; letter-spacing:.2px; }
.oi-brand-sub { color:#68756B; font-size:12px; margin-top:3px; }
.oi-hero {
    background: linear-gradient(115deg, #E5ECE3 0%, #F1F0E7 100%);
    border:1px solid #DCE4D9; border-radius:22px;
    padding:30px 32px; margin:4px 0 22px 0;
}
.oi-eyebrow {
    color:#647A68; font-size:11px; letter-spacing:1.7px;
    text-transform:uppercase; font-weight:700;
}
.oi-hero h1 { color:#303A34; font-size:34px; margin:7px 0 8px 0; }
.oi-hero p { color:#66736A; font-size:15px; margin:0; }
.oi-card {
    background:#FFFFFF; border:1px solid #E4E8DF;
    border-radius:16px; padding:18px 19px; min-height:118px;
}
.oi-card-label { color:#788279; font-size:12px; margin-bottom:8px; }
.oi-card-value { color:#303A34; font-size:25px; font-weight:750; }
.oi-card-help { color:#7A847B; font-size:12px; margin-top:5px; }
.oi-section { color:#303A34; font-size:20px; font-weight:700; margin:8px 0 4px; }
div[data-testid="stMetric"] {
    background:#FFFFFF; border:1px solid #E4E8DF;
    border-radius:14px; padding:14px 16px;
}
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {
    background:#718875; color:#FFFFFF; border:1px solid #718875;
    border-radius:10px; font-weight:650;
}
.stButton > button:hover, .stDownloadButton > button:hover,
.stFormSubmitButton > button:hover {
    background:#526B58; color:#FFFFFF; border-color:#526B58;
}
div[role="radiogroup"] label { background:transparent; }
.stTabs [data-baseweb="tab"] { color:#526B58; }
.stTabs [aria-selected="true"] { color:#526B58 !important; }
hr { border-color:#E2E7DE; }
.small-muted { color:#758078; font-size:12px; }
</style>
""", unsafe_allow_html=True)

# -------------------- MODEL --------------------
if not MODEL_PATH.exists():
    st.error("File obesity_rf_model.joblib tidak ditemukan. Pastikan file model berada satu folder dengan app.py.")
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

# -------------------- SESSION STATE --------------------
if "history" not in st.session_state:
    st.session_state.history = []
if "profile" not in st.session_state:
    st.session_state.profile = None
if "latest_result" not in st.session_state:
    st.session_state.latest_result = None
if "latest_probabilities" not in st.session_state:
    st.session_state.latest_probabilities = None
if "nutrition_result" not in st.session_state:
    st.session_state.nutrition_result = None

# -------------------- HELPERS --------------------
def bmi_interpretation(bmi):
    if bmi < 18.5:
        return "Berat badan kurang"
    if bmi < 25:
        return "Rentang normal"
    if bmi < 30:
        return "Berat badan berlebih"
    return "Obesitas menurut ambang IMT dewasa WHO"

def calculate_bmr(age, gender, height_cm, weight_kg):
    # Mifflin-St Jeor equation
    base = (10 * weight_kg) + (6.25 * height_cm) - (5 * age)
    return base + 5 if gender == "Male" else base - 161

def make_pdf(result, probabilities=None, nutrition=None):
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
        from reportlab.lib import colors
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import mm
    except ImportError:
        return None
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=18*mm, leftMargin=18*mm,
                            topMargin=17*mm, bottomMargin=17*mm)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="OIHeading", parent=styles["Title"], textColor=colors.HexColor("#526B58"), spaceAfter=8))
    styles.add(ParagraphStyle(name="OISub", parent=styles["Heading2"], textColor=colors.HexColor("#526B58"), spaceBefore=12))
    story = [
        Paragraph("Obesity Intelligence", styles["OIHeading"]),
        Paragraph("Laporan demonstrasi analisis antropometri", styles["Normal"]),
        Spacer(1, 8),
        Paragraph("Hasil klasifikasi", styles["OISub"])
    ]
    rows = [["Parameter", "Hasil"]]
    for key, value in result.items():
        rows.append([str(key), str(value)])
    table = Table(rows, colWidths=[65*mm, 95*mm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#E5ECE3")),
        ("TEXTCOLOR", (0,0), (-1,0), colors.HexColor("#303A34")),
        ("GRID", (0,0), (-1,-1), .4, colors.HexColor("#DCE4D9")),
        ("PADDING", (0,0), (-1,-1), 7),
        ("VALIGN", (0,0), (-1,-1), "TOP")
    ]))
    story.extend([table, Spacer(1, 8)])
    if probabilities is not None:
        story.append(Paragraph("Distribusi probabilitas keluaran model", styles["OISub"]))
        p_rows = [["Kategori", "Probabilitas model"]]
        for _, row in probabilities.iterrows():
            p_rows.append([str(row["Kategori"]), f'{row["Probabilitas model (%)"]:.2f}%'])
        p_table = Table(p_rows, colWidths=[95*mm, 65*mm])
        p_table.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#E5ECE3")),
            ("GRID", (0,0), (-1,-1), .4, colors.HexColor("#DCE4D9")),
            ("PADDING", (0,0), (-1,-1), 6)
        ]))
        story.append(p_table)
    if nutrition is not None:
        story.append(Paragraph("Estimasi kebutuhan energi dan protein", styles["OISub"]))
        n_rows = [["Parameter", "Estimasi"]] + [[str(k), str(v)] for k, v in nutrition.items()]
        n_table = Table(n_rows, colWidths=[80*mm, 80*mm])
        n_table.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#E5ECE3")),
            ("GRID", (0,0), (-1,-1), .4, colors.HexColor("#DCE4D9")),
            ("PADDING", (0,0), (-1,-1), 6)
        ]))
        story.append(n_table)
    story.extend([
        Spacer(1, 14),
        Paragraph("<b>Catatan:</b> Laporan ini merupakan keluaran prototipe edukasi. Klasifikasi model bukan diagnosis dan probabilitas model bukan probabilitas klinis individual. Estimasi TDEE dan protein merupakan pendekatan umum, bukan resep diet individual.", styles["BodyText"])
    ])
    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()

# -------------------- SIDEBAR NAV --------------------
with st.sidebar:
    st.markdown("""
    <div class="oi-brand">
      <div class="oi-brand-mark">🌿</div>
      <div class="oi-brand-name">Obesity Intelligence</div>
      <div class="oi-brand-sub">Anthropometric & Nutrition Platform</div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()
    page = st.radio(
        "NAVIGASI UTAMA",
        ["Dashboard", "Klasifikasi Obesitas", "TDEE & Nutrisi", "Riwayat Analisis", "Edukasi", "Informasi Model"],
        label_visibility="visible"
    )
    st.divider()
    st.caption("PROTOTIPE • TEKNOLOGI KEDOKTERAN")
    st.warning("Jangan masukkan nama lengkap, nomor identitas, atau data pasien yang dapat mengidentifikasi seseorang.")

# -------------------- DASHBOARD --------------------
if page == "Dashboard":
    st.markdown("""
    <div class="oi-hero">
      <div class="oi-eyebrow">TEKNOLOGI KEDOKTERAN • MACHINE LEARNING</div>
      <h1>Obesity Intelligence</h1>
      <p>Platform demonstrasi untuk klasifikasi tingkat obesitas berbasis antropometri dan estimasi kebutuhan energi serta protein.</p>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('<div class="oi-section">Selamat datang 👋</div>', unsafe_allow_html=True)
    st.write("Pilih fitur yang ingin kamu gunakan. Data antropometri dari menu klasifikasi dapat digunakan kembali pada menu TDEE & Nutrisi.")
    c1, c2, c3 = st.columns(3)
    c1.markdown(f'<div class="oi-card"><div class="oi-card-label">Algoritma klasifikasi</div><div class="oi-card-value">Random Forest</div><div class="oi-card-help">300 decision trees</div></div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="oi-card"><div class="oi-card-label">Akurasi pengujian</div><div class="oi-card-value">{metrics.get("accuracy", 0)*100:.2f}%</div><div class="oi-card-help">Hold-out test set</div></div>', unsafe_allow_html=True)
    c3.markdown(f'<div class="oi-card"><div class="oi-card-label">Jumlah analisis sesi ini</div><div class="oi-card-value">{len(st.session_state.history)}</div><div class="oi-card-help">Disimpan sementara di sesi</div></div>', unsafe_allow_html=True)
    st.markdown("### Mulai dari sini")
    a, b = st.columns(2)
    with a:
        with st.container(border=True):
            st.markdown("#### 🧮 Klasifikasi Obesitas")
            st.write("Masukkan usia, jenis kelamin, tinggi, dan berat badan untuk melihat keluaran klasifikasi model.")
            st.caption("Buka melalui navigasi di sisi kiri.")
    with b:
        with st.container(border=True):
            st.markdown("#### 🌱 TDEE & Nutrisi")
            st.write("Estimasi kebutuhan kalori harian berdasarkan aktivitas dan simulasi target protein.")
            st.caption("Buka melalui navigasi di sisi kiri.")
    st.info("Gunakan hasil sebagai bahan demonstrasi dan edukasi. Aplikasi ini belum divalidasi untuk pengambilan keputusan klinis.")

# -------------------- CLASSIFICATION --------------------
elif page == "Klasifikasi Obesitas":
    st.markdown('<div class="oi-section">Klasifikasi tingkat obesitas</div>', unsafe_allow_html=True)
    st.caption("Masukkan data antropometri untuk memperoleh kategori keluaran model Random Forest.")
    with st.form("classification_form"):
        c1, c2 = st.columns(2)
        with c1:
            name = st.text_input("Kode responden (opsional)", placeholder="Contoh: R-001")
            age = st.number_input("Usia (tahun)", min_value=18, max_value=100, value=21, step=1)
            gender = st.selectbox("Jenis kelamin", ["Male", "Female"], format_func=lambda x: "Laki-laki" if x == "Male" else "Perempuan")
        with c2:
            height_cm = st.number_input("Tinggi badan (cm)", min_value=100.0, max_value=230.0, value=170.0, step=0.5)
            weight_kg = st.number_input("Berat badan (kg)", min_value=25.0, max_value=250.0, value=70.0, step=0.5)
        submitted = st.form_submit_button("Analisis tingkat obesitas", use_container_width=True)
    if submitted:
        input_df = pd.DataFrame([{
            "Gender": gender, "Age": float(age),
            "Height": float(height_cm)/100.0, "Weight": float(weight_kg)
        }])
        try:
            prediction = str(model.predict(input_df)[0]).replace("_", " ")
            probabilities = model.predict_proba(input_df)[0]
            bmi = float(weight_kg) / ((float(height_cm)/100.0)**2)
            probability_df = pd.DataFrame({
                "Kategori": [str(x).replace("_", " ") for x in class_labels],
                "Probabilitas model (%)": [float(p)*100 for p in probabilities]
            }).sort_values("Probabilitas model (%)", ascending=False)
            result = {
                "Waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Kode responden": name.strip() or "Tidak diisi",
                "Usia": int(age),
                "Jenis kelamin": "Laki-laki" if gender == "Male" else "Perempuan",
                "Tinggi badan (cm)": float(height_cm),
                "Berat badan (kg)": float(weight_kg),
                "IMT (kg/m²)": round(bmi, 2),
                "Interpretasi IMT dewasa": bmi_interpretation(bmi),
                "Kategori keluaran model": prediction,
                "Probabilitas tertinggi (%)": round(float(max(probabilities))*100, 2)
            }
            st.session_state.latest_result = result
            st.session_state.latest_probabilities = probability_df
            st.session_state.profile = {
                "age": int(age), "gender": gender,
                "height_cm": float(height_cm), "weight_kg": float(weight_kg)
            }
            st.session_state.history.insert(0, result)
        except Exception as exc:
            st.error(f"Prediksi gagal dilakukan: {exc}")
    if st.session_state.latest_result:
        result = st.session_state.latest_result
        probs = st.session_state.latest_probabilities
        st.divider()
        st.success(f"Kategori dengan probabilitas model tertinggi: **{result['Kategori keluaran model']}**")
        m1, m2, m3 = st.columns(3)
        m1.metric("IMT", f"{result['IMT (kg/m²)']:.2f} kg/m²")
        m2.metric("Kategori model", result["Kategori keluaran model"])
        m3.metric("Probabilitas tertinggi", f"{result['Probabilitas tertinggi (%)']:.1f}%")
        st.info(f"Interpretasi IMT dewasa secara terpisah: **{result['Interpretasi IMT dewasa']}**. Kategori IMT dan kategori model tidak selalu identik.")
        chart_df = probs.set_index("Kategori")
        st.markdown("#### Distribusi probabilitas keluaran model")
        st.bar_chart(chart_df)
        st.dataframe(probs.assign(**{"Probabilitas model (%)": probs["Probabilitas model (%)"].map(lambda x: f"{x:.2f}%")}), hide_index=True, use_container_width=True)
        st.caption("Probabilitas merupakan keluaran model untuk masing-masing kelas, bukan probabilitas klinis individual dan belum tentu terkalibrasi.")
        pdf_bytes = make_pdf(result, probs, st.session_state.nutrition_result)
        if pdf_bytes:
            st.download_button("Unduh laporan PDF", pdf_bytes, "laporan_obesity_intelligence.pdf", "application/pdf")
        else:
            st.info("Untuk mengaktifkan laporan PDF, tambahkan paket reportlab ke requirements.txt.")
        report_text = "LAPORAN OBESITY INTELLIGENCE\n\n" + "\n".join(f"{k}: {v}" for k, v in result.items())
        st.download_button("Unduh ringkasan TXT", report_text, "laporan_obesity_intelligence.txt", "text/plain")

# -------------------- TDEE & NUTRITION --------------------
elif page == "TDEE & Nutrisi":
    st.markdown('<div class="oi-section">TDEE & rekomendasi nutrisi</div>', unsafe_allow_html=True)
    st.write("Estimasi kebutuhan energi menggunakan persamaan Mifflin-St Jeor dan faktor aktivitas fisik.")
    profile = st.session_state.profile
    if profile:
        st.success("Data antropometri terakhir dari menu Klasifikasi Obesitas sudah tersedia. Kamu tetap bisa mengubahnya di bawah.")
    with st.form("nutrition_form"):
        defaults = profile or {"age": 21, "gender": "Male", "height_cm": 170.0, "weight_kg": 70.0}
        c1, c2 = st.columns(2)
        with c1:
            n_age = st.number_input("Usia (tahun)", 18, 100, int(defaults["age"]), key="n_age")
            n_gender = st.selectbox("Jenis kelamin", ["Male", "Female"], index=0 if defaults["gender"] == "Male" else 1, format_func=lambda x: "Laki-laki" if x == "Male" else "Perempuan", key="n_gender")
            n_height = st.number_input("Tinggi badan (cm)", 100.0, 230.0, float(defaults["height_cm"]), step=0.5, key="n_height")
        with c2:
            n_weight = st.number_input("Berat badan (kg)", 25.0, 250.0, float(defaults["weight_kg"]), step=0.5, key="n_weight")
            activity_options = {
                "Sedentari (minim aktivitas)": 1.2,
                "Ringan (olahraga 1–3 hari/minggu)": 1.375,
                "Sedang (olahraga 3–5 hari/minggu)": 1.55,
                "Tinggi (olahraga 6–7 hari/minggu)": 1.725,
                "Sangat tinggi (aktivitas fisik berat)": 1.9
            }
            activity_label = st.selectbox("Tingkat aktivitas fisik", list(activity_options.keys()))
        nutrition_submit = st.form_submit_button("Hitung kebutuhan energi & protein", use_container_width=True)
    if nutrition_submit:
        bmr = calculate_bmr(n_age, n_gender, n_height, n_weight)
        tdee = bmr * activity_options[activity_label]
        nutrition = {
            "BMR": round(bmr),
            "TDEE": round(tdee),
            "Defisit (TDEE − 350 sampai 500)": f"{round(tdee-500):,}–{round(tdee-350):,} kkal/hari",
            "Maintenance": f"{round(tdee):,} kkal/hari",
            "Surplus (TDEE + 350 sampai 500)": f"{round(tdee+350):,}–{round(tdee+500):,} kkal/hari",
            "Protein 1,2 g/kg": f"{n_weight*1.2:.1f} g/hari",
            "Protein 1,5 g/kg": f"{n_weight*1.5:.1f} g/hari",
            "Protein 2,0 g/kg": f"{n_weight*2.0:.1f} g/hari",
            "Aktivitas": activity_label
        }
        st.session_state.nutrition_result = nutrition
        st.session_state.nutrition_inputs = {
            "Usia": n_age, "Jenis kelamin": "Laki-laki" if n_gender == "Male" else "Perempuan",
            "Tinggi badan": n_height, "Berat badan": n_weight
        }
    if st.session_state.nutrition_result:
        n = st.session_state.nutrition_result
        st.divider()
        st.markdown("#### Estimasi kebutuhan energi")
        x1, x2 = st.columns(2)
        x1.metric("BMR", f'{n["BMR"]:,} kkal/hari')
        x2.metric("TDEE", f'{n["TDEE"]:,} kkal/hari')
        energy_df = pd.DataFrame({
            "Target": ["Defisit (tengah rentang)", "Maintenance", "Surplus (tengah rentang)"],
            "Kalori (kkal)": [
                n["TDEE"] - 425, n["TDEE"], n["TDEE"] + 425
            ]
        }).set_index("Target")
        st.bar_chart(energy_df)
        st.dataframe(pd.DataFrame([
            ["Defisit", n["Defisit (TDEE − 350 sampai 500)"]],
            ["Maintenance", n["Maintenance"]],
            ["Surplus", n["Surplus (TDEE + 350 sampai 500)"]]
        ], columns=["Strategi", "Estimasi kalori"]), hide_index=True, use_container_width=True)
        st.markdown("#### Estimasi kebutuhan protein")
        protein_df = pd.DataFrame({
            "Target protein": ["1,2 g/kg", "1,5 g/kg", "2,0 g/kg"],
            "Protein (gram/hari)": [
                round(float(n["Protein 1,2 g/kg"].split()[0]), 1),
                round(float(n["Protein 1,5 g/kg"].split()[0]), 1),
                round(float(n["Protein 2,0 g/kg"].split()[0]), 1)
            ]
        }).set_index("Target protein")
        st.bar_chart(protein_df)
        st.dataframe(protein_df.reset_index(), hide_index=True, use_container_width=True)
        st.caption("Angka protein dihitung dari berat badan aktual sebagai simulasi edukasi. Pada individu dengan obesitas, penggunaan berat badan aktual dapat menghasilkan estimasi yang terlalu tinggi; pendekatan berat badan ideal/adjusted dan kondisi klinis perlu dipertimbangkan oleh ahli gizi atau dokter.")
        st.warning("Defisit atau surplus 350–500 kkal merupakan simulasi umum, bukan target yang otomatis sesuai untuk setiap orang. Persamaan TDEE hanya estimasi dan dapat berbeda dari kebutuhan energi aktual. Tidak ditujukan untuk anak, kehamilan, menyusui, atau kondisi medis tertentu.")
        if st.session_state.latest_result:
            pdf_bytes = make_pdf(st.session_state.latest_result, st.session_state.latest_probabilities, n)
            if pdf_bytes:
                st.download_button("Unduh laporan PDF (klasifikasi + nutrisi)", pdf_bytes, "laporan_obesity_nutrition.pdf", "application/pdf")

# -------------------- HISTORY --------------------
elif page == "Riwayat Analisis":
    st.markdown('<div class="oi-section">Riwayat analisis sesi</div>', unsafe_allow_html=True)
    st.caption("Riwayat hanya tersimpan sementara di sesi aplikasi dan tidak menjadi rekam medis permanen.")
    if st.session_state.history:
        history_df = pd.DataFrame(st.session_state.history)
        st.dataframe(history_df, use_container_width=True, hide_index=True)
        st.download_button("Unduh riwayat CSV", history_df.to_csv(index=False).encode("utf-8-sig"), "riwayat_obesity_intelligence.csv", "text/csv")
        if st.button("Hapus riwayat sesi"):
            st.session_state.history = []
            st.session_state.latest_result = None
            st.session_state.latest_probabilities = None
            st.rerun()
    else:
        st.info("Belum ada riwayat. Jalankan analisis pada menu Klasifikasi Obesitas.")

# -------------------- EDUCATION --------------------
elif page == "Edukasi":
    st.markdown('<div class="oi-section">Edukasi antropometri & nutrisi</div>', unsafe_allow_html=True)
    with st.expander("Indeks Massa Tubuh (IMT)", expanded=True):
        st.write("IMT membandingkan berat badan dengan kuadrat tinggi badan.")
        st.latex(r"IMT = \\frac{Berat\\ badan\\ (kg)}{Tinggi\\ badan\\ (m)^2}")
        st.write("| IMT dewasa (kg/m²) | Kategori |")
        st.write("|---:|---|")
        st.write("| < 18,5 | Berat badan kurang |")
        st.write("| 18,5–24,9 | Rentang normal |")
        st.write("| 25,0–29,9 | Berat badan berlebih |")
        st.write("| ≥ 30,0 | Obesitas |")
    with st.expander("Apa itu BMR dan TDEE?"):
        st.write("BMR adalah perkiraan energi yang digunakan tubuh saat istirahat untuk mempertahankan fungsi dasar. TDEE memperkirakan total pengeluaran energi harian setelah mempertimbangkan aktivitas fisik.")
    with st.expander("Apa arti defisit, maintenance, dan surplus?"):
        st.write("- Defisit: asupan energi di bawah TDEE.\n- Maintenance: asupan mendekati TDEE.\n- Surplus: asupan di atas TDEE.")
    with st.expander("Mengapa kebutuhan protein berbeda?"):
        st.write("Estimasi gram protein dapat dihitung berdasarkan berat badan dan target gram per kilogram. Kebutuhan aktual dipengaruhi tujuan, aktivitas, usia, dan kondisi kesehatan.")

# -------------------- MODEL INFO --------------------
elif page == "Informasi Model":
    st.markdown('<div class="oi-section">Informasi dan evaluasi model</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Accuracy", f'{metrics.get("accuracy", 0)*100:.2f}%')
    c2.metric("Macro F1-score", f'{metrics.get("macro_f1", 0):.4f}')
    c3.metric("Jumlah data uji", str(metrics.get("test_size", "-")))
    st.markdown("#### Metodologi")
    st.markdown("""
    - Algoritma: Random Forest Classifier.
    - Jumlah pohon keputusan: 300.
    - Fitur: jenis kelamin, usia, tinggi badan, dan berat badan.
    - Target: tujuh kategori `NObeyesdad`.
    - Pembagian data: 80% pelatihan dan 20% pengujian secara stratified.
    - Dataset: UCI Machine Learning Repository, dataset ID 544.
    """)
    try:
        classifier = model.named_steps["classifier"]
        preprocessor = model.named_steps["preprocess"]
        feature_names = preprocessor.get_feature_names_out()
        importance_df = pd.DataFrame({
            "Fitur": feature_names,
            "Feature importance": classifier.feature_importances_
        }).sort_values("Feature importance", ascending=False)
        st.markdown("#### Feature importance")
        st.bar_chart(importance_df.set_index("Fitur"))
        st.caption("Feature importance menunjukkan kontribusi relatif dalam model, bukan hubungan sebab-akibat.")
    except Exception:
        st.info("Feature importance tidak tersedia dari artefak model.")
    with st.expander("Classification report"):
        st.text(metrics.get("classification_report", "Tidak tersedia."))
    st.warning("Dataset berasal dari individu di Meksiko, Peru, dan Kolombia, bukan sampel representatif Indonesia. Label target berkaitan erat dengan IMT yang dihitung dari tinggi dan berat badan. Karena itu, model mengklasifikasikan kategori pada dataset dan bukan memprediksi kejadian obesitas di masa depan. Model belum tervalidasi untuk diagnosis atau keputusan klinis.")
    st.caption("Prototipe demonstrasi akademik. Jangan gunakan sebagai pengganti penilaian tenaga kesehatan.")

st.divider()
st.caption("Obesity Intelligence • Prototipe project akhir Teknologi Kedokteran • Sage & Cream Edition")

