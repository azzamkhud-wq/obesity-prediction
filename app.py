import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go
from pathlib import Path
from datetime import datetime, timezone
from io import BytesIO
import json
import html

st.set_page_config(
    page_title="Obesity Intelligence",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = Path(__file__).parent / "obesity_rf_model.joblib"

# -------------------- THEME --------------------
st.markdown("""
<style>
:root { --sage:#718875; --sage-dark:#526B58; --sage-light:#E5ECE3;
        --cream:#F7F6F0; --ink:#303A34; --muted:#758078; --line:#E4E8DF; }
.stApp { background:var(--cream); color:var(--ink); }
[data-testid="stSidebar"] { background:#E7EDE4; border-right:1px solid #D8E1D6; }
[data-testid="stSidebar"] * { color:#303A34; }
.oi-brand { padding:8px 2px 18px; }
.oi-mark { display:inline-flex; align-items:center; justify-content:center;
 width:42px;height:42px;border-radius:13px;background:#718875;color:white;
 font-size:22px;margin-bottom:10px; }
.oi-name { font-size:19px;font-weight:750;letter-spacing:.2px; }
.oi-sub { color:#68756B;font-size:12px;margin-top:3px; }
.oi-hero { background:linear-gradient(115deg,#E5ECE3 0%,#F1F0E7 100%);
 border:1px solid #DCE4D9;border-radius:22px;padding:28px 30px;margin:4px 0 22px; }
.oi-eyebrow { color:#647A68;font-size:11px;letter-spacing:1.7px;text-transform:uppercase;font-weight:700; }
.oi-hero h1 { color:#303A34;font-size:34px;margin:7px 0 8px; }
.oi-hero p { color:#66736A;font-size:15px;margin:0; }
.oi-card { background:#fff;border:1px solid #E4E8DF;border-radius:16px;padding:17px 18px;min-height:112px; }
.oi-card-label { color:#788279;font-size:12px;margin-bottom:8px; }
.oi-card-value { color:#303A34;font-size:24px;font-weight:750; }
.oi-card-help { color:#7A847B;font-size:12px;margin-top:5px; }
.oi-section { color:#303A34;font-size:21px;font-weight:750;margin:8px 0 4px; }
.oi-muted { color:#758078;font-size:12px; }
div[data-testid="stMetric"] { background:#fff;border:1px solid #E4E8DF;border-radius:14px;padding:13px 15px; }
.stButton>button,.stDownloadButton>button,.stFormSubmitButton>button {
 background:#718875;color:#fff;border:1px solid #718875;border-radius:10px;font-weight:650; }
.stButton>button:hover,.stDownloadButton>button:hover,.stFormSubmitButton>button:hover {
 background:#526B58;color:#fff;border-color:#526B58; }
.stTabs [aria-selected="true"] { color:#526B58 !important; }
hr { border-color:#E2E7DE; }
</style>
""", unsafe_allow_html=True)

# -------------------- MODEL --------------------
if not MODEL_PATH.exists():
    st.error("File obesity_rf_model.joblib tidak ditemukan. Letakkan file model di folder yang sama dengan app.py.")
    st.stop()

@st.cache_resource
def load_model(path):
    return joblib.load(path)

try:
    bundle = load_model(str(MODEL_PATH))
    model = bundle["model"]
    metrics = bundle.get("metrics", {})
    stored_labels = bundle.get("class_labels")
    model_labels = getattr(model, "classes_", None)
    if model_labels is None and hasattr(model, "named_steps"):
        model_labels = getattr(model.named_steps.get("classifier"), "classes_", None)
    class_labels = list(model_labels) if model_labels is not None else list(stored_labels or [])
    if not class_labels:
        raise ValueError("Label kelas tidak ditemukan pada artefak model.")
except Exception as exc:
    st.error(f"Model gagal dimuat: {exc}")
    st.stop()

# -------------------- SESSION STATE --------------------
defaults = {
    "history": [], "profile": None, "latest_result": None,
    "latest_probabilities": None, "nutrition_result": None,
    "nutrition_inputs": None, "admin_authenticated": False,
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# -------------------- HELPERS --------------------
def bmi_interpretation(bmi):
    if bmi < 18.5: return "Berat badan kurang"
    if bmi < 25: return "Rentang normal"
    if bmi < 30: return "Berat badan berlebih"
    return "Obesitas menurut ambang IMT dewasa WHO"

def bmi_advice(bmi):
    if bmi < 18.5:
        return ("Fokus pada kecukupan energi dan zat gizi. Bila berat badan turun tanpa disengaja "
                "atau disertai keluhan, konsultasikan dengan dokter atau ahli gizi.")
    if bmi < 25:
        return ("Pertahankan pola makan beragam, aktivitas fisik teratur, tidur cukup, "
                "dan pemantauan kesehatan berkala.")
    if bmi < 30:
        return ("Pertimbangkan perubahan kebiasaan secara bertahap: pola makan seimbang, "
                "aktivitas fisik yang sesuai kemampuan, tidur cukup, dan pemantauan berkala.")
    return ("Pertimbangkan konsultasi dengan dokter atau ahli gizi untuk penilaian menyeluruh. "
            "Fokus pada kebiasaan sehat dan target yang realistis, bukan perubahan ekstrem.")

def calculate_bmr(age, gender, height_cm, weight_kg):
    base = 10 * weight_kg + 6.25 * height_cm - 5 * age
    return base + 5 if gender == "Male" else base - 161

def donut_chart(labels, values, title, center_text=None):
    fig = go.Figure(data=[go.Pie(
        labels=labels, values=values, hole=.68, sort=False,
        marker=dict(colors=["#718875","#A9B9A6","#D8C9A7","#B77D62","#8C9A83","#D9DED4","#9AAB9A"]),
        textinfo="label+percent", textposition="outside",
        hovertemplate="%{label}<br>%{value}<extra></extra>",
    )])
    fig.update_layout(
        title=dict(text=title, x=.03, font=dict(size=16, color="#303A34")),
        showlegend=False, height=340, margin=dict(l=20,r=20,t=55,b=20),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        annotations=[dict(text=center_text or "", x=.5, y=.5, showarrow=False,
                          font=dict(size=15, color="#526B58"))],
    )
    return fig

def gauge_chart(value, title, suffix="", maximum=None, steps=None):
    maximum = maximum or max(40, value * 1.25)
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=value,
        number={"suffix":suffix, "font":{"size":27,"color":"#303A34"}},
        title={"text":title, "font":{"size":15,"color":"#526B58"}},
        gauge={"axis":{"range":[0,maximum],"tickcolor":"#758078"},
               "bar":{"color":"#718875"},
               "bgcolor":"#E9EDE6","borderwidth":0,
               "steps":steps or [{"range":[0,maximum],"color":"#E9EDE6"}]},
    ))
    fig.update_layout(height=270, margin=dict(l=25,r=25,t=55,b=20),
                      paper_bgcolor="rgba(0,0,0,0)")
    return fig

def safe_float(value, default=0):
    try: return float(value)
    except (TypeError, ValueError): return default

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
    styles.add(ParagraphStyle(name="OIHeading", parent=styles["Title"],
                              textColor=colors.HexColor("#526B58"), spaceAfter=8))
    styles.add(ParagraphStyle(name="OISub", parent=styles["Heading2"],
                              textColor=colors.HexColor("#526B58"), spaceBefore=12))
    story = [Paragraph("Obesity Intelligence", styles["OIHeading"]),
             Paragraph("Laporan demonstrasi analisis antropometri", styles["Normal"]),
             Spacer(1, 8), Paragraph("Hasil klasifikasi", styles["OISub"])]
    rows = [["Parameter", "Hasil"]]
    for key, value in result.items():
        rows.append([html.escape(str(key)), html.escape(str(value))])
    table = Table(rows, colWidths=[65*mm, 95*mm])
    table.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#E5ECE3")),
        ("GRID",(0,0),(-1,-1),.4,colors.HexColor("#DCE4D9")),
        ("PADDING",(0,0),(-1,-1),7),("VALIGN",(0,0),(-1,-1),"TOP")
    ]))
    story.extend([table, Spacer(1, 8)])
    if probabilities is not None:
        story.append(Paragraph("Distribusi keluaran model", styles["OISub"]))
        p_rows = [["Kategori", "Keluaran model (%)"]]
        for _, row in probabilities.iterrows():
            p_rows.append([html.escape(str(row["Kategori"])),
                           f'{row["Probabilitas model (%)"]:.2f}%'])
        p_table = Table(p_rows, colWidths=[95*mm,65*mm])
        p_table.setStyle(TableStyle([
            ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#E5ECE3")),
            ("GRID",(0,0),(-1,-1),.4,colors.HexColor("#DCE4D9")),
            ("PADDING",(0,0),(-1,-1),6)
        ]))
        story.append(p_table)
    if nutrition:
        story.append(Paragraph("Estimasi energi dan protein", styles["OISub"]))
        n_rows = [["Parameter","Estimasi"]] + [
            [html.escape(str(k)), html.escape(str(v))] for k,v in nutrition.items()
        ]
        n_table = Table(n_rows, colWidths=[80*mm,80*mm])
        n_table.setStyle(TableStyle([
            ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#E5ECE3")),
            ("GRID",(0,0),(-1,-1),.4,colors.HexColor("#DCE4D9")),
            ("PADDING",(0,0),(-1,-1),6)
        ]))
        story.append(n_table)
    story.extend([Spacer(1,14), Paragraph(
        "<b>Catatan:</b> Laporan ini merupakan keluaran prototipe edukasi. "
        "Klasifikasi model bukan diagnosis; distribusi probabilitas bukan probabilitas "
        "klinis individual. TDEE dan protein merupakan estimasi umum, bukan resep diet.",
        styles["BodyText"])])
    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


# -------------------- SIDEBAR --------------------
PAGES = [
    "Dashboard", "Klasifikasi Obesitas", "Rekomendasi Personal",
    "TDEE & Nutrisi", "Riwayat Analisis", "Edukasi",
    "Informasi Model",
]
with st.sidebar:
    st.markdown("""
    <div class="oi-brand">
      <div class="oi-mark">🌿</div>
      <div class="oi-name">Obesity Intelligence</div>
      <div class="oi-sub">Anthropometric & Nutrition Platform</div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()
    page = st.radio("NAVIGASI UTAMA", PAGES)
    st.divider()
    st.caption("PROTOTIPE • TEKNOLOGI KEDOKTERAN")
    st.warning("Hindari memasukkan nama lengkap, NIK, nomor telepon, atau identitas pasien.")

# -------------------- DASHBOARD --------------------
if page == "Dashboard":
    st.markdown("""
    <div class="oi-dashboard-hero">
      <div class="oi-dashboard-kicker">TEKNOLOGI KEDOKTERAN · MACHINE LEARNING</div>
      <div class="oi-dashboard-title">Obesity Intelligence</div>
      <p class="oi-dashboard-copy">
        Kenali hasil klasifikasi antropometri, pahami kebutuhan energi dan protein,
        serta pelajari konsep kesehatan melalui satu platform edukasi.
      </p>
      <div style="margin-top:15px">
        <span class="oi-dashboard-pill">🌿 Sage &amp; Cream Edition</span>
        <span class="oi-dashboard-pill">Random Forest</span>
        <span class="oi-dashboard-pill">Health Education</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="oi-section">Ringkasan aplikasi</div>', unsafe_allow_html=True)
    st.caption("Informasi model dan aktivitas penggunaan pada sesi yang sedang berjalan.")
    s1, s2, s3, s4 = st.columns(4)
    stats = [
        (s1, "Algoritma", "Random Forest", "Model klasifikasi"),
        (s2, "Akurasi pengujian", f'{safe_float(metrics.get("accuracy"))*100:.2f}%', "Berdasarkan artefak model"),
        (s3, "Analisis sesi ini", str(len(st.session_state.history)), "Tersimpan sementara"),
        (s4, "Interpretasi IMT", "WHO dewasa", "Ditampilkan terpisah dari model"),
    ]
    for col, label, value, note in stats:
        col.markdown(
            f'<div class="oi-stat-card"><div class="oi-stat-label">{label}</div>'
            f'<div class="oi-stat-value">{value}</div><div class="oi-stat-note">{note}</div></div>',
            unsafe_allow_html=True
        )

    st.markdown('<div class="oi-section" style="margin-top:26px">Jelajahi fitur</div>', unsafe_allow_html=True)
    st.caption("Pilih menu melalui navigasi di sebelah kiri untuk membuka fitur berikut.")
    feature_rows = [
        [
            ("🧮", "Klasifikasi Obesitas", "Masukkan usia, jenis kelamin, tinggi, dan berat badan untuk melihat kategori keluaran Random Forest serta distribusi kelas."),
            ("🌱", "Rekomendasi Personal", "Pelajari interpretasi IMT dan saran edukatif terkait pola makan, aktivitas fisik, tidur, serta pemantauan berat badan."),
        ],
        [
            ("⚖️", "TDEE & Nutrisi", "Hitung estimasi BMR dan TDEE, lalu bandingkan skenario energi serta kebutuhan protein."),
            ("📚", "Edukasi", "Pelajari obesitas, IMT, energi, protein, aktivitas fisik, dan dasar machine learning."),
        ],
        [
            ("🗂️", "Riwayat Analisis", "Tinjau hasil analisis selama sesi aktif dan ekspor data riwayat."),
            ("🔬", "Informasi Model", "Lihat metodologi, metrik evaluasi, feature importance, serta keterbatasan model."),
        ],
    ]
    for row in feature_rows:
        left, right = st.columns(2, gap="large")
        for col, item in zip((left, right), row):
            icon, title, description = item
            with col:
                st.markdown(
                    f'<div class="oi-feature-card"><div class="oi-feature-icon">{icon}</div>'
                    f'<div class="oi-feature-title">{title}</div>'
                    f'<div class="oi-feature-copy">{description}</div></div>',
                    unsafe_allow_html=True
                )

    st.markdown('<div class="oi-section" style="margin-top:26px">Cara menggunakan aplikasi</div>', unsafe_allow_html=True)
    st.caption("Ikuti alur sederhana berikut untuk memahami hasil secara bertahap.")
    steps = [
        ("01", "Masukkan data", "Isi data antropometri pada menu klasifikasi."),
        ("02", "Pahami hasil", "Baca kategori model dan interpretasi IMT secara terpisah."),
        ("03", "Lihat rekomendasi", "Gunakan saran personal sebagai bahan edukasi."),
        ("04", "Pelajari nutrisi", "Simulasikan energi dan protein sesuai data masukan."),
    ]
    step_cols = st.columns(4, gap="medium")
    for col, (number, title, copy) in zip(step_cols, steps):
        with col:
            st.markdown(
                f'<div class="oi-step-card"><div class="oi-step-number">LANGKAH {number}</div>'
                f'<div class="oi-step-title">{title}</div><div class="oi-step-copy">{copy}</div></div>',
                unsafe_allow_html=True
            )

    st.markdown("")
    with st.expander("Catatan penting sebelum menggunakan aplikasi"):
        st.write(
            "Obesity Intelligence merupakan prototipe akademik untuk demonstrasi klasifikasi dan "
            "edukasi. Keluaran model bukan diagnosis maupun prediksi risiko obesitas di masa depan. "
            "Probabilitas kelas merupakan keluaran model, bukan probabilitas klinis individual. "
            "Estimasi energi dan protein bersifat umum dan bukan resep diet individual."
        )
    st.caption("Obesity Intelligence · Prototipe project akhir Teknologi Kedokteran")


# -------------------- CLASSIFICATION --------------------
elif page == "Klasifikasi Obesitas":
    st.markdown('<div class="oi-section">Klasifikasi tingkat obesitas</div>', unsafe_allow_html=True)
    st.caption("Masukkan data antropometri. Sistem menampilkan kategori hasil model dan IMT yang dihitung terpisah.")
    with st.form("classification_form"):
        c1,c2 = st.columns(2)
        with c1:
            respondent_code = st.text_input("Kode responden (opsional)", placeholder="Contoh: R-001")
            age = st.number_input("Usia (tahun)", 18, 100, 21, 1)
            gender = st.selectbox("Jenis kelamin", ["Male","Female"],
                                  format_func=lambda x: "Laki-laki" if x=="Male" else "Perempuan")
        with c2:
            height_cm = st.number_input("Tinggi badan (cm)", 100.0, 230.0, 170.0, .5)
            weight_kg = st.number_input("Berat badan (kg)", 25.0, 250.0, 70.0, .5)
        consent = st.checkbox("Saya menyetujui penyimpanan data analisis ini untuk keperluan demonstrasi penelitian (opsional).")
        submitted = st.form_submit_button("Analisis tingkat obesitas", use_container_width=True)
    if submitted:
        input_df = pd.DataFrame([{
            "Gender": gender, "Age": float(age),
            "Height": float(height_cm)/100.0, "Weight": float(weight_kg)
        }])
        try:
            prediction = str(model.predict(input_df)[0]).replace("_"," ")
            raw_prob = model.predict_proba(input_df)[0]
            bmi = float(weight_kg) / (float(height_cm)/100.0)**2
            probability_df = pd.DataFrame({
                "Kategori": [str(x).replace("_"," ") for x in class_labels],
                "Probabilitas model (%)": [float(p)*100 for p in raw_prob]
            }).sort_values("Probabilitas model (%)", ascending=False)
            result = {
                "Waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Kode responden": respondent_code.strip() or "Tidak diisi",
                "Usia": int(age),
                "Jenis kelamin": "Laki-laki" if gender=="Male" else "Perempuan",
                "Tinggi badan (cm)": float(height_cm),
                "Berat badan (kg)": float(weight_kg),
                "IMT (kg/m²)": round(bmi,2),
                "Interpretasi IMT dewasa": bmi_interpretation(bmi),
                "Kategori keluaran model": prediction,
                "Probabilitas tertinggi (%)": round(float(max(raw_prob))*100,2),
            }
            st.session_state.latest_result = result
            st.session_state.latest_probabilities = probability_df
            st.session_state.profile = {"age":int(age),"gender":gender,
                "height_cm":float(height_cm),"weight_kg":float(weight_kg)}
            st.session_state.history.insert(0,result)
            st.session_state.consent_latest = bool(consent)
            st.info("Hasil disimpan sementara di riwayat sesi ini. Aplikasi belum menggunakan database terpusat.")
        except Exception as exc:
            st.error(f"Prediksi gagal dilakukan: {exc}")
    if st.session_state.latest_result:
        r = st.session_state.latest_result
        probs = st.session_state.latest_probabilities
        st.divider()
        st.success(f"Kategori keluaran model tertinggi: **{r['Kategori keluaran model']}**")
        x,y,z = st.columns(3)
        x.metric("IMT", f"{r['IMT (kg/m²)']:.2f} kg/m²")
        y.metric("Kategori model", r["Kategori keluaran model"])
        z.metric("Keluaran tertinggi", f"{r['Probabilitas tertinggi (%)']:.1f}%")
        st.info(f"Interpretasi IMT dewasa secara terpisah: **{r['Interpretasi IMT dewasa']}**. Kategori model dan kategori IMT berasal dari pendekatan berbeda dan tidak harus identik.")
        left,right = st.columns([1,1])
        with left:
            st.plotly_chart(gauge_chart(r["IMT (kg/m²)"],"Indeks Massa Tubuh"," kg/m²",maximum=45,
                steps=[{"range":[0,18.5],"color":"#E8E2D5"},{"range":[18.5,25],"color":"#DCE8D9"},{"range":[25,30],"color":"#E9DCC2"},{"range":[30,45],"color":"#E7CFC3"}]), use_container_width=True)
        with right:
            st.plotly_chart(donut_chart(probs["Kategori"].tolist(),probs["Probabilitas model (%)"].tolist(),
                "Distribusi keluaran model","Model"), use_container_width=True)
        st.dataframe(probs.style.format({"Probabilitas model (%)":"{:.2f}%"}),
                     hide_index=True,use_container_width=True)
        st.caption("Persentase adalah keluaran model untuk kelas-kelas target, bukan probabilitas klinis individual dan belum tentu terkalibrasi.")
        pdf = make_pdf(r,probs,st.session_state.nutrition_result)
        if pdf:
            st.download_button("Unduh laporan PDF",pdf,"laporan_obesity_intelligence.pdf","application/pdf")
        st.download_button("Unduh ringkasan TXT","\n".join(f"{k}: {v}" for k,v in r.items()),
                           "laporan_obesity_intelligence.txt","text/plain")

# -------------------- PERSONAL RECOMMENDATIONS --------------------
elif page == "Rekomendasi Personal":
    st.markdown('<div class="oi-section">Rekomendasi personal berbasis edukasi</div>', unsafe_allow_html=True)
    r = st.session_state.latest_result
    if not r:
        st.info("Lakukan analisis terlebih dahulu pada menu Klasifikasi Obesitas agar halaman ini dapat menampilkan interpretasi IMT.")
    else:
        bmi = r["IMT (kg/m²)"]
        st.metric("IMT terakhir",f"{bmi:.2f} kg/m²",r["Interpretasi IMT dewasa"])
        st.write(bmi_advice(bmi))
        st.markdown("#### Kebiasaan sehat yang dapat dipertimbangkan")
        suggestions = [
            ("Pola makan","Utamakan variasi sayur, buah, sumber protein, dan karbohidrat berserat. Perhatikan porsi dan pola makan secara keseluruhan."),
            ("Aktivitas fisik","Pilih aktivitas yang aman dan dapat dilakukan konsisten. Tingkatkan durasi atau intensitas secara bertahap sesuai kemampuan."),
            ("Tidur","Jaga jadwal tidur yang teratur dan durasi tidur yang cukup."),
            ("Pemantauan","Pantau perubahan berat badan dan kebiasaan secara berkala tanpa berfokus pada angka harian saja."),
        ]
        for title,desc in suggestions:
            with st.container(border=True):
                st.markdown(f"**{title}**")
                st.write(desc)
        st.markdown("#### Checklist kebiasaan harian")
        checks = ["Mengonsumsi makanan beragam","Mengonsumsi sumber protein","Melakukan aktivitas fisik sesuai kemampuan","Minum air yang cukup","Menjaga waktu tidur"]
        for item in checks:
            st.checkbox(item,key="rec_"+item)
        st.warning("Segera konsultasikan kepada dokter bila terdapat keluhan, perubahan berat badan yang tidak disengaja, penyakit penyerta, atau kebutuhan perubahan pola makan yang khusus. IMT merupakan alat skrining dan tidak menilai komposisi maupun distribusi lemak tubuh.")

# -------------------- TDEE & NUTRITION --------------------
elif page == "TDEE & Nutrisi":
    st.markdown('<div class="oi-section">TDEE & nutrisi</div>', unsafe_allow_html=True)
    st.write("Estimasi BMR menggunakan persamaan Mifflin–St Jeor; TDEE dihitung dengan faktor aktivitas.")
    profile = st.session_state.profile
    defaults_n = profile or {"age":21,"gender":"Male","height_cm":170.0,"weight_kg":70.0}
    with st.form("nutrition_form"):
        c1,c2 = st.columns(2)
        with c1:
            n_age = st.number_input("Usia (tahun)",18,100,int(defaults_n["age"]),key="n_age")
            n_gender = st.selectbox("Jenis kelamin",["Male","Female"],
                index=0 if defaults_n["gender"]=="Male" else 1,
                format_func=lambda x:"Laki-laki" if x=="Male" else "Perempuan",key="n_gender")
            n_height = st.number_input("Tinggi badan (cm)",100.0,230.0,float(defaults_n["height_cm"]),.5,key="n_height")
        with c2:
            n_weight = st.number_input("Berat badan (kg)",25.0,250.0,float(defaults_n["weight_kg"]),.5,key="n_weight")
            activity = {
                "Sedentari (minim aktivitas)":1.2,
                "Ringan (olahraga 1–3 hari/minggu)":1.375,
                "Sedang (olahraga 3–5 hari/minggu)":1.55,
                "Tinggi (olahraga 6–7 hari/minggu)":1.725,
                "Sangat tinggi (aktivitas berat)":1.9,
            }
            activity_label = st.selectbox("Tingkat aktivitas",list(activity.keys()))
        calc = st.form_submit_button("Hitung kebutuhan energi & protein",use_container_width=True)
    if calc:
        bmr = calculate_bmr(n_age,n_gender,n_height,n_weight)
        tdee = bmr*activity[activity_label]
        n = {
            "BMR":round(bmr),"TDEE":round(tdee),
            "Defisit (simulasi)":f"{round(tdee-500):,}–{round(tdee-350):,} kkal/hari",
            "Maintenance":f"{round(tdee):,} kkal/hari",
            "Surplus (simulasi)":f"{round(tdee+350):,}–{round(tdee+500):,} kkal/hari",
            "Protein 1,2 g/kg":f"{n_weight*1.2:.1f} g/hari",
            "Protein 1,5 g/kg":f"{n_weight*1.5:.1f} g/hari",
            "Protein 2,0 g/kg":f"{n_weight*2.0:.1f} g/hari",
            "Aktivitas":activity_label,
        }
        st.session_state.nutrition_result = n
        st.session_state.nutrition_inputs = {"age":n_age,"gender":n_gender,"height_cm":n_height,"weight_kg":n_weight}
    if st.session_state.nutrition_result:
        n = st.session_state.nutrition_result
        st.divider()
        p,q = st.columns(2)
        p.metric("BMR",f'{n["BMR"]:,} kkal/hari')
        q.metric("TDEE",f'{n["TDEE"]:,} kkal/hari')
        st.markdown("#### Simulasi energi harian")
        energy_values = [n["TDEE"]-425,n["TDEE"],n["TDEE"]+425]
        ecols = st.columns(3)
        for col,label,val in zip(ecols,["Defisit*","Maintenance","Surplus*"],energy_values):
            with col:
                st.plotly_chart(gauge_chart(val,label," kkal",maximum=max(3500,val*1.25)),use_container_width=True)
        st.caption("*Defisit dan surplus pada visual menggunakan titik tengah rentang ±350–500 kkal. Ini hanya simulasi, bukan target yang otomatis sesuai.")
        st.dataframe(pd.DataFrame([
            ["Defisit",n["Defisit (simulasi)"]],["Maintenance",n["Maintenance"]],["Surplus",n["Surplus (simulasi)"]]
        ],columns=["Strategi","Estimasi"]),hide_index=True,use_container_width=True)
        st.markdown("#### Simulasi target protein")
        protein_values = [float(n["Protein 1,2 g/kg"].split()[0]),float(n["Protein 1,5 g/kg"].split()[0]),float(n["Protein 2,0 g/kg"].split()[0])]
        pc = st.columns(3)
        for col,label,val in zip(pc,["1,2 g/kg","1,5 g/kg","2,0 g/kg"],protein_values):
            with col:
                st.plotly_chart(gauge_chart(val,label," g/hari",maximum=max(200,val*1.25)),use_container_width=True)
        st.caption("Angka dihitung dari berat badan aktual sebagai simulasi edukasi. Pada individu dengan obesitas, pengalian berat badan aktual dapat menghasilkan estimasi terlalu tinggi; berat badan ideal/adjusted dan kondisi klinis perlu dipertimbangkan tenaga kesehatan.")
        st.markdown("#### Memahami protein")
        t1,t2,t3 = st.tabs(["Asupan kurang","Asupan memadai","Asupan berlebihan"])
        with t1:
            st.write("Asupan protein yang tidak mencukupi dalam jangka panjang dapat mengganggu pemeliharaan massa otot, perbaikan jaringan, dan pemulihan. Dampaknya bergantung pada derajat kekurangan dan kondisi individu.")
        with t2:
            st.write("Asupan yang sesuai kebutuhan membantu pemeliharaan dan perbaikan jaringan, pembentukan enzim dan hormon, serta fungsi tubuh. Kebutuhan tidak sama pada setiap orang.")
        with t3:
            st.write("Protein berlebihan tidak otomatis membentuk otot lebih banyak. Asupan berlebih dapat menambah total kalori dan menggeser variasi makanan lain. Orang dengan penyakit ginjal perlu berkonsultasi sebelum mengubah asupan protein.")
        st.markdown("#### Contoh sumber protein")
        st.write("Telur, ikan, ayam, susu, tempe, tahu, kacang-kacangan, dan produk olahannya. Porsi dan kandungan protein bervariasi menurut jenis serta cara pengolahan.")
        st.warning("Mifflin–St Jeor dan faktor aktivitas hanya menghasilkan estimasi. Simulasi defisit/surplus bukan resep diet individual. Halaman ini tidak ditujukan untuk anak, kehamilan, menyusui, atau kondisi medis tertentu.")
        if st.session_state.latest_result:
            pdf = make_pdf(st.session_state.latest_result,st.session_state.latest_probabilities,n)
            if pdf: st.download_button("Unduh laporan PDF (klasifikasi + nutrisi)",pdf,"laporan_obesity_nutrition.pdf","application/pdf")

# -------------------- HISTORY --------------------
elif page == "Riwayat Analisis":
    st.markdown('<div class="oi-section">Riwayat analisis sesi</div>',unsafe_allow_html=True)
    st.caption("Riwayat pada halaman ini tersimpan sementara di sesi browser, bukan database permanen.")
    if st.session_state.history:
        df = pd.DataFrame(st.session_state.history)
        st.dataframe(df,hide_index=True,use_container_width=True)
        st.download_button("Unduh riwayat CSV",df.to_csv(index=False).encode("utf-8-sig"),
                           "riwayat_obesity_intelligence.csv","text/csv")
        if st.button("Hapus riwayat sesi"):
            st.session_state.history=[]
            st.session_state.latest_result=None
            st.session_state.latest_probabilities=None
            st.rerun()
    else:
        st.info("Belum ada riwayat. Jalankan analisis pada menu Klasifikasi Obesitas.")

# -------------------- EDUCATION --------------------
elif page == "Edukasi":
    st.markdown('<div class="oi-section">Pusat edukasi antropometri, obesitas & nutrisi</div>', unsafe_allow_html=True)
    st.write("Bagian ini menjelaskan konsep yang digunakan dalam aplikasi. Materi bersifat edukatif dan tidak menggantikan penilaian tenaga kesehatan.")

    tabs = st.tabs([
        "Obesitas", "IMT", "Energi", "Protein", "Aktivitas", "Machine Learning"
    ])

    with tabs[0]:
        st.markdown("### Mengenal obesitas")
        st.write(
            "Obesitas merupakan kondisi penumpukan lemak tubuh berlebihan yang dapat berdampak "
            "terhadap kesehatan. Obesitas bersifat multifaktorial: dipengaruhi interaksi faktor "
            "biologis, perilaku, lingkungan, sosial, dan genetik."
        )
        st.markdown("#### Faktor yang dapat berperan")
        st.markdown("""
        - **Pola makan:** asupan energi yang secara konsisten melebihi pengeluaran energi, pola makan tinggi energi, dan ukuran porsi.
        - **Aktivitas fisik:** aktivitas harian rendah dan terlalu banyak waktu sedentari.
        - **Biologis dan genetik:** variasi genetik, usia, hormon, dan riwayat keluarga.
        - **Tidur dan psikososial:** durasi/kualitas tidur, stres, serta faktor kesehatan mental.
        - **Lingkungan:** akses terhadap makanan sehat, ruang aktivitas fisik, pekerjaan, dan kondisi sosial ekonomi.
        - **Obat atau kondisi medis tertentu:** beberapa terapi dan penyakit dapat memengaruhi berat badan.
        """)
        st.markdown("#### Dampak kesehatan yang berkaitan")
        st.markdown("""
        Obesitas berhubungan dengan peningkatan risiko diabetes melitus tipe 2, hipertensi,
        dislipidemia, penyakit kardiovaskular, penyakit hati berlemak terkait disfungsi metabolik,
        obstructive sleep apnea, osteoartritis, dan beberapa jenis kanker. Risiko seseorang tidak
        ditentukan oleh berat badan saja; distribusi lemak, riwayat kesehatan, dan faktor lain juga penting.
        """)
        st.info("Obesitas bukan semata-mata masalah kemauan pribadi. Penilaian dan penanganannya perlu mempertimbangkan berbagai faktor individu dan lingkungan.")

    with tabs[1]:
        st.markdown("### Indeks Massa Tubuh (IMT)")
        st.write(
            "IMT adalah indeks sederhana yang membandingkan berat badan dengan kuadrat tinggi badan. "
            "Pada orang dewasa, IMT dapat digunakan sebagai alat skrining awal status berat badan."
        )
        st.latex(r"\mathrm{IMT} = \frac{\mathrm{Berat\ badan\ (kg)}}{\mathrm{Tinggi\ badan\ (m)}^2}")
        st.markdown("#### Kategori IMT dewasa menurut klasifikasi WHO")
        st.table(pd.DataFrame([
            ["< 18,5", "Berat badan kurang"],
            ["18,5–24,9", "Rentang normal"],
            ["25,0–29,9", "Berat badan berlebih"],
            ["≥ 30,0", "Obesitas"],
        ], columns=["IMT (kg/m²)", "Kategori"]))
        st.markdown("#### Contoh perhitungan")
        st.write("Seseorang memiliki berat badan 70 kg dan tinggi badan 1,70 m.")
        st.latex(r"\mathrm{IMT} = \frac{70}{1.70^2} = 24.2\ \mathrm{kg/m^2}")
        st.success("Hasil 24,2 kg/m² termasuk rentang normal menurut kategori WHO untuk orang dewasa.")
        st.markdown("#### Keterbatasan IMT")
        st.markdown("""
        - Tidak membedakan massa lemak dan massa otot.
        - Tidak menunjukkan distribusi lemak, misalnya lemak abdominal.
        - Interpretasi dapat berbeda pada kelompok usia dan populasi tertentu.
        - Tidak dapat digunakan sendiri untuk menegakkan diagnosis atau menentukan risiko klinis individual.
        """)
        st.warning("Aplikasi ini menampilkan kategori WHO dewasa sebagai interpretasi IMT terpisah. Kategori IMT tidak selalu sama dengan label yang diprediksi model machine learning.")

    with tabs[2]:
        st.markdown("### BMR, TDEE, dan keseimbangan energi")
        st.markdown("#### Apa itu BMR?")
        st.write(
            "Basal Metabolic Rate (BMR) adalah perkiraan energi yang dibutuhkan tubuh saat istirahat "
            "untuk mempertahankan fungsi dasar, seperti pernapasan, sirkulasi, aktivitas sistem saraf, "
            "dan pemeliharaan suhu tubuh."
        )
        st.markdown("#### Apa itu TDEE?")
        st.write(
            "Total Daily Energy Expenditure (TDEE) adalah perkiraan total energi yang dikeluarkan "
            "dalam satu hari. TDEE mencakup metabolisme basal, efek termik makanan, dan energi untuk "
            "aktivitas fisik."
        )
        st.markdown("#### Persamaan Mifflin–St Jeor")
        st.latex(r"\mathrm{BMR}_{laki-laki}=10W+6.25H-5A+5")
        st.latex(r"\mathrm{BMR}_{perempuan}=10W+6.25H-5A-161")
        st.caption("W = berat badan (kg), H = tinggi badan (cm), dan A = usia (tahun). Persamaan menghasilkan estimasi kkal/hari.")
        st.latex(r"\mathrm{TDEE}=\mathrm{BMR}\times\mathrm{faktor\ aktivitas}")
        st.markdown("#### Faktor aktivitas yang digunakan aplikasi")
        st.table(pd.DataFrame([
            ["Sedentari", "1,20", "Aktivitas harian sangat minim"],
            ["Ringan", "1,375", "Aktivitas/olahraga ringan sekitar 1–3 hari per minggu"],
            ["Sedang", "1,55", "Aktivitas/olahraga sedang sekitar 3–5 hari per minggu"],
            ["Tinggi", "1,725", "Aktivitas berat sekitar 6–7 hari per minggu"],
            ["Sangat tinggi", "1,90", "Latihan atau pekerjaan fisik sangat berat"],
        ], columns=["Kategori", "Faktor", "Gambaran umum"]))
        st.caption("Faktor aktivitas merupakan pendekatan. Kebutuhan energi aktual dapat berbeda karena pekerjaan, komposisi tubuh, kondisi kesehatan, dan variasi aktivitas sehari-hari.")

    with tabs[3]:
        st.markdown("### Defisit, maintenance, dan surplus energi")
        st.markdown("""
        - **Defisit energi:** asupan energi lebih rendah daripada TDEE. Dalam jangka waktu tertentu,
          kondisi ini dapat mendukung penurunan berat badan.
        - **Maintenance:** asupan energi mendekati TDEE sehingga berat badan cenderung stabil dalam
          jangka panjang, meskipun fluktuasi harian tetap normal.
        - **Surplus energi:** asupan energi lebih tinggi daripada TDEE. Jika berlangsung konsisten,
          kondisi ini dapat mendukung peningkatan berat badan.
        """)
        st.markdown("#### Simulasi yang digunakan pada aplikasi")
        st.table(pd.DataFrame([
            ["Defisit", "TDEE − 350 sampai 500 kkal/hari"],
            ["Maintenance", "Mendekati TDEE"],
            ["Surplus", "TDEE + 350 sampai 500 kkal/hari"],
        ], columns=["Strategi", "Simulasi energi"]))
        st.warning(
            "Rentang ±350–500 kkal merupakan simulasi edukasi umum, bukan rekomendasi yang otomatis "
            "sesuai untuk setiap orang. Kebutuhan energi tidak boleh ditentukan hanya dari kalkulator. "
            "Anak/remaja, kehamilan, menyusui, riwayat gangguan makan, dan kondisi medis tertentu "
            "memerlukan pendekatan profesional."
        )
        st.markdown("#### Prinsip praktis pemenuhan energi")
        st.markdown("""
        - Perhatikan pola makan secara keseluruhan, bukan hanya satu jenis makanan.
        - Utamakan makanan beragam dengan sumber karbohidrat, protein, lemak, sayur, dan buah.
        - Sesuaikan porsi dengan kebutuhan, aktivitas, rasa lapar/kenyang, dan kondisi kesehatan.
        - Hindari pembatasan ekstrem dan perubahan berat badan yang terlalu cepat.
        """)

    with tabs[4]:
        st.markdown("### Protein: fungsi dan kebutuhan")
        st.write(
            "Protein tersusun atas asam amino dan berperan dalam pembentukan serta perbaikan jaringan, "
            "pemeliharaan massa otot, pembentukan enzim dan hormon, transport zat, serta fungsi sistem imun."
        )
        st.markdown("#### Simulasi target protein di aplikasi")
        st.table(pd.DataFrame([
            ["1,2 g/kg/hari", "84 g/hari", "70 kg × 1,2"],
            ["1,5 g/kg/hari", "105 g/hari", "70 kg × 1,5"],
            ["2,0 g/kg/hari", "140 g/hari", "70 kg × 2,0"],
        ], columns=["Skenario", "Hasil contoh (70 kg)", "Perhitungan"]))
        st.caption("Angka tersebut adalah skenario perhitungan, bukan label kebutuhan rendah, normal, atau berlebih. Kebutuhan protein dipengaruhi usia, aktivitas, tujuan, asupan energi, dan kondisi kesehatan.")
        st.markdown("#### Jika asupan protein tidak mencukupi")
        st.markdown("""
        Asupan yang tidak memadai dalam jangka panjang dapat mengganggu pemeliharaan dan perbaikan
        jaringan, pemulihan setelah aktivitas, serta pemeliharaan massa otot. Dampaknya bergantung
        pada tingkat kekurangan, durasi, dan kondisi gizi secara keseluruhan.
        """)
        st.markdown("#### Jika kebutuhan protein terpenuhi")
        st.markdown("""
        Asupan yang memadai membantu pemeliharaan jaringan dan massa otot, mendukung pemulihan,
        serta menyediakan asam amino untuk pembentukan berbagai protein tubuh. Protein tetap perlu
        dikonsumsi bersama zat gizi lain dalam pola makan seimbang.
        """)
        st.markdown("#### Jika asupan terlalu tinggi")
        st.markdown("""
        Konsumsi protein lebih tinggi tidak otomatis menghasilkan otot lebih besar. Jika menambah
        asupan energi total, hal tersebut dapat berkontribusi pada surplus energi. Pola makan yang
        terlalu berfokus pada protein juga dapat mengurangi ruang untuk serat dan zat gizi lain.
        Individu dengan penyakit ginjal atau kondisi medis tertentu perlu berkonsultasi sebelum
        meningkatkan asupan protein.
        """)
        st.markdown("#### Sumber protein")
        st.markdown("""
        **Hewani:** telur, ikan, ayam, daging, susu, yoghurt.

        **Nabati:** tempe, tahu, kacang-kacangan, lentil, dan produk kedelai.
        """)
        st.info("Pada individu dengan obesitas, perhitungan gram protein berdasarkan berat badan aktual dapat menghasilkan angka yang tinggi. Penentuan target dapat memerlukan berat badan ideal/adjusted dan penilaian dokter atau ahli gizi.")

    with tabs[5]:
        st.markdown("### Aktivitas fisik dan pengelolaan berat badan")
        st.write(
            "Aktivitas fisik membantu kesehatan jantung dan metabolik, kebugaran, fungsi otot dan "
            "tulang, kesehatan mental, serta pengelolaan berat badan. Aktivitas dapat berupa olahraga "
            "terencana maupun gerak sehari-hari."
        )
        st.markdown("#### Contoh aktivitas")
        st.markdown("""
        - Aerobik: jalan cepat, bersepeda, berenang, atau menari.
        - Penguatan otot: latihan beban atau latihan menggunakan berat badan sendiri.
        - Aktivitas harian: berjalan kaki, menggunakan tangga, berdiri dan bergerak secara berkala.
        """)
        st.markdown("#### Kebiasaan pendukung")
        st.markdown("""
        - Tingkatkan aktivitas secara bertahap sesuai kemampuan.
        - Kombinasikan aktivitas aerobik dan penguatan otot.
        - Kurangi waktu duduk berkepanjangan dengan jeda bergerak.
        - Jaga tidur yang cukup dan konsisten.
        - Pantau perkembangan secara berkala tanpa berfokus pada angka timbangan saja.
        """)
        st.warning("Pilih aktivitas sesuai kemampuan dan kondisi kesehatan. Hentikan aktivitas dan cari pertolongan medis bila muncul nyeri dada, sesak berat, pingsan, atau gejala mengkhawatirkan.")

    st.markdown("### Cara kerja klasifikasi machine learning")
    st.write(
        "Machine learning adalah pendekatan komputasi yang mempelajari pola dari data untuk "
        "menghasilkan prediksi atau klasifikasi. Pada aplikasi ini, Random Forest digunakan untuk "
        "memetakan data antropometri ke salah satu kelas yang dipelajari selama pelatihan."
    )
    st.markdown("#### Random Forest secara sederhana")
    st.markdown("""
    1. Data pelatihan digunakan untuk membangun banyak pohon keputusan.
    2. Setiap pohon menghasilkan prediksi berdasarkan pola pada fitur masukan.
    3. Hasil dari banyak pohon digabungkan untuk menentukan kelas akhir.
    4. Jika model menyediakan `predict_proba`, aplikasi menampilkan distribusi keluaran model untuk kelas-kelas tersebut.
    """)
    st.markdown("#### Fitur dan target")
    st.markdown("""
    - **Fitur yang dimasukkan:** jenis kelamin, usia, tinggi badan, dan berat badan.
    - **Target:** kategori tingkat obesitas pada dataset.
    - **IMT:** dihitung terpisah oleh aplikasi untuk edukasi dan tidak dimasukkan sebagai fitur tambahan jika model dilatih dengan empat fitur di atas.
    """)
    st.markdown("#### Cara membaca hasil")
    st.markdown("""
    - Kategori model adalah kelas yang dipilih model berdasarkan pola yang dipelajari.
    - Angka pada distribusi kelas merupakan keluaran probabilitas model, bukan probabilitas klinis individual.
    - Kategori model dan kategori IMT dihitung dengan pendekatan berbeda sehingga hasilnya dapat berbeda.
    """)
    st.warning(
        "Model bukan alat diagnosis, bukan prediksi risiko obesitas di masa depan, dan belum "
        "divalidasi untuk keputusan klinis pada populasi Indonesia. Dataset dan keterbatasan model "
        "dijelaskan lebih lanjut pada menu Informasi Model."
    )
    with st.expander("Referensi dan bacaan lanjutan"):
        st.markdown("""
        - World Health Organization (WHO). *Obesity and overweight*. https://www.who.int/news-room/fact-sheets/detail/obesity-and-overweight
        - World Health Organization (WHO). *Obesity: preventing and managing the global epidemic*.
        - Mifflin MD, et al. A new predictive equation for resting energy expenditure in healthy individuals. *The American Journal of Clinical Nutrition*. 1990.
        - UCI Machine Learning Repository. *Estimation of Obesity Levels Based on Eating Habits and Physical Condition*. https://archive.ics.uci.edu/dataset/544
        """)

# -------------------- MODEL INFORMATION --------------------
elif page == "Informasi Model":
    st.markdown('<div class="oi-section">Informasi dan evaluasi model</div>',unsafe_allow_html=True)
    c1,c2,c3 = st.columns(3)
    c1.metric("Accuracy",f'{safe_float(metrics.get("accuracy"))*100:.2f}%')
    c2.metric("Macro F1-score",f'{safe_float(metrics.get("macro_f1")):.4f}' if metrics.get("macro_f1") is not None else "Tidak tersedia")
    c3.metric("Jumlah data uji",str(metrics.get("test_size","-")))
    st.markdown("#### Metodologi")
    st.markdown("""
    - Algoritma: Random Forest Classifier.
    - Jumlah pohon: 300 (sesuai konfigurasi proyek).
    - Fitur: jenis kelamin, usia, tinggi badan, dan berat badan.
    - Target: tujuh kategori `NObeyesdad`.
    - Pembagian data: 80% pelatihan dan 20% pengujian secara stratified (sesuai rancangan proyek).
    - Dataset: UCI Machine Learning Repository, dataset ID 544.
    """)
    try:
        classifier = model.named_steps["classifier"]
        preprocessor = model.named_steps["preprocess"]
        names = preprocessor.get_feature_names_out()
        imp = pd.DataFrame({"Fitur":names,"Feature importance":classifier.feature_importances_}).sort_values("Feature importance",ascending=False)
        st.markdown("#### Feature importance")
        st.plotly_chart(go.Figure(go.Bar(x=imp["Feature importance"],y=imp["Fitur"],orientation="h",
            marker_color="#718875")).update_layout(height=330,margin=dict(l=20,r=20,t=20,b=20),
            paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",yaxis={"autorange":"reversed"}),use_container_width=True)
        st.caption("Feature importance menggambarkan kontribusi relatif dalam model, bukan hubungan sebab-akibat.")
    except Exception:
        st.info("Feature importance tidak dapat dibaca dari struktur artefak model.")
    with st.expander("Classification report"):
        st.text(metrics.get("classification_report","Tidak tersedia pada artefak model."))
    st.warning("Dataset UCI 544 berasal dari individu di Meksiko, Peru, dan Kolombia, bukan sampel representatif Indonesia. Label target berkaitan erat dengan IMT yang diturunkan dari tinggi dan berat badan. Model mengklasifikasikan label pada dataset dan bukan memprediksi risiko kejadian obesitas di masa depan. Model belum tervalidasi untuk diagnosis atau keputusan klinis.")
    st.caption("Sebelum presentasi, cocokkan seluruh metrik dan konfigurasi metodologi dengan hasil aktual train_model.py/artefak model.")

st.divider()
st.caption("Obesity Intelligence • Prototipe project akhir Teknologi Kedokteran • Sage & Cream Edition")
