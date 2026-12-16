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
    # Hindari label di luar irisan karena mudah bertumpuk pada tujuh kelas,
    # terutama ketika beberapa kelas memiliki persentase sangat kecil atau nol.
    colors = ["#718875","#A9B9A6","#D8C9A7","#B77D62","#8C9A83","#D9DED4","#9AAB9A"]
    fig = go.Figure(data=[go.Pie(
        labels=labels,
        values=values,
        hole=.66,
        sort=False,
        marker=dict(colors=colors[:len(labels)], line=dict(color="#F7F6F0", width=2)),
        textinfo="percent",
        textposition="inside",
        insidetextorientation="horizontal",
        hovertemplate="<b>%{label}</b><br>Proporsi keluaran: %{percent}<extra></extra>",
        domain=dict(x=[0.02,0.62], y=[0.08,0.94]),
    )])
    fig.update_layout(
        title=dict(text=title, x=.02, y=.98, font=dict(size=17, color="#303A34")),
        showlegend=True,
        legend=dict(
            orientation="v", x=.68, xanchor="left", y=.52, yanchor="middle",
            font=dict(size=12, color="#526B58"),
            bgcolor="rgba(0,0,0,0)",
            itemsizing="constant",
        ),
        uniformtext=dict(minsize=10, mode="hide"),
        height=420,
        margin=dict(l=12,r=24,t=58,b=18),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        annotations=[dict(
            text=center_text or "Kelas",
            x=.32, y=.51, showarrow=False,
            font=dict(size=16, color="#526B58")
        )],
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
    <div style="
        background:linear-gradient(120deg,#E8EEE5 0%,#F5F3EB 100%);
        border:1px solid #DCE4D9;border-radius:18px;
        padding:26px 28px;margin:4px 0 22px 0;">
        <div style="font-size:11px;letter-spacing:1.4px;font-weight:700;color:#718875;">
            TEKNOLOGI KEDOKTERAN
        </div>
        <div style="font-size:30px;line-height:1.2;font-weight:750;color:#303A34;margin:8px 0;">
            Obesity Intelligence
        </div>
        <div style="font-size:14px;line-height:1.6;color:#68756B;max-width:680px;">
            Platform klasifikasi antropometri dan edukasi untuk membantu memahami
            status berat badan, kebutuhan energi, serta nutrisi.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("#### Ringkasan")
    m1, m2, m3 = st.columns(3, gap="medium")
    with m1:
        with st.container(border=True):
            st.caption("ALGORITMA")
            st.markdown("**Random Forest**")
            st.caption("Model klasifikasi")
    with m2:
        with st.container(border=True):
            st.caption("AKURASI PENGUJIAN")
            st.markdown(f"**{safe_float(metrics.get('accuracy'))*100:.2f}%**")
            st.caption("Berdasarkan artefak model")
    with m3:
        with st.container(border=True):
            st.caption("ANALISIS SESI INI")
            st.markdown(f"**{len(st.session_state.history)}**")
            st.caption("Riwayat sementara")

    st.markdown("#### Fitur utama")
    st.caption("Pilih salah satu menu pada navigasi di sebelah kiri.")
    left, right = st.columns(2, gap="medium")

    feature_data = [
        (left, [
            ("Klasifikasi Obesitas", "Analisis data antropometri dan lihat hasil klasifikasi model."),
            ("TDEE & Nutrisi", "Estimasi kebutuhan energi serta simulasi kebutuhan protein."),
            ("Riwayat Analisis", "Tinjau dan unduh hasil analisis selama sesi berlangsung."),
        ]),
        (right, [
            ("Rekomendasi Personal", "Baca saran edukatif terkait pola makan, aktivitas, dan kebiasaan sehat."),
            ("Edukasi", "Pelajari obesitas, IMT, energi, protein, dan machine learning."),
            ("Informasi Model", "Lihat metode, evaluasi, dan keterbatasan model."),
        ]),
    ]
    for col, features in feature_data:
        with col:
            for title, description in features:
                with st.container(border=True):
                    st.markdown(f"**{title}**")
                    st.caption(description)

    st.caption(
        "Catatan: aplikasi ini merupakan prototipe edukasi. Hasil klasifikasi bukan diagnosis "
        "dan estimasi nutrisi bukan pengganti konsultasi tenaga kesehatan."
    )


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
        st.markdown("#### Indeks Massa Tubuh")
        st.plotly_chart(gauge_chart(r["IMT (kg/m²)"],"Indeks Massa Tubuh"," kg/m²",maximum=45,
            steps=[{"range":[0,18.5],"color":"#E8E2D5"},{"range":[18.5,25],"color":"#DCE8D9"},{"range":[25,30],"color":"#E9DCC2"},{"range":[30,45],"color":"#E7CFC3"}]),
            use_container_width=True)
        st.markdown("#### Distribusi keluaran model")
        st.plotly_chart(donut_chart(probs["Kategori"].tolist(),probs["Probabilitas model (%)"].tolist(),
            "Proporsi keluaran untuk setiap kelas","Kelas"), use_container_width=True)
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
    st.markdown('<div class="oi-section">Rekomendasi personal</div>', unsafe_allow_html=True)
    r = st.session_state.latest_result

    if not r:
        st.markdown("""
        <div style="background:#F3F5EF;border:1px solid #DDE5D8;border-radius:18px;padding:26px;">
            <div style="font-size:30px;margin-bottom:8px;">🌱</div>
            <div style="font-size:21px;font-weight:700;color:#35443A;">Mulai dari hasil analisismu</div>
            <div style="color:#647166;margin-top:7px;line-height:1.6;">
                Lakukan analisis terlebih dahulu pada menu <b>Klasifikasi Obesitas</b>.
                Setelah itu, rekomendasi pola makan dan aktivitas akan ditampilkan sesuai kategori IMT.
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        bmi = float(r["IMT (kg/m²)"])

        # Rekomendasi dikelompokkan berdasarkan rentang IMT dewasa WHO.
        if bmi < 18.5:
            category = "Berat badan kurang"
            emoji = "🌾"
            tone = "#F4E8D6"
            accent = "#9B7042"
            headline = "Prioritaskan kecukupan energi dan zat gizi."
            explanation = ("IMT berada di bawah rentang normal dewasa. Fokus awal adalah memastikan asupan "
                           "makanan cukup, beragam, dan teratur. IMT saja belum menjelaskan penyebab berat badan rendah.")
            nutrition = [
                "Usahakan jadwal makan utama teratur dan tambahkan camilan bergizi bila diperlukan.",
                "Sertakan sumber protein pada waktu makan, misalnya telur, ikan, ayam, susu, tahu, atau tempe.",
                "Pilih makanan padat gizi seperti kacang-kacangan, alpukat, susu, dan sumber karbohidrat.",
                "Hindari menaikkan berat badan secara ekstrem atau hanya mengandalkan makanan tinggi gula."
            ]
            activity = [
                "Pilih aktivitas ringan hingga sedang yang nyaman dan dapat dilakukan konsisten.",
                "Latihan kekuatan ringan dapat dipertimbangkan untuk mendukung massa otot bila kondisi memungkinkan.",
                "Jika mudah lelah atau berat badan turun tanpa disengaja, periksakan diri sebelum meningkatkan latihan."
            ]
            focus = ["Makan teratur dan cukup", "Variasikan sumber protein", "Pantau perubahan berat badan secara berkala"]
            consult = "Konsultasikan dengan dokter atau ahli gizi, terutama bila berat badan turun tanpa disengaja, nafsu makan menurun, atau terdapat keluhan."
        elif bmi < 25:
            category = "Rentang normal"
            emoji = "🌿"
            tone = "#E7F0E6"
            accent = "#52765B"
            headline = "Pertahankan kebiasaan sehat yang sudah berjalan."
            explanation = ("IMT berada pada rentang normal dewasa. Tujuan utamanya bukan menurunkan berat badan, "
                           "melainkan menjaga pola makan, kebugaran, dan kesehatan metabolik.")
            nutrition = [
                "Pertahankan pola makan beragam yang mencakup sayur, buah, sumber protein, dan karbohidrat berserat.",
                "Sesuaikan porsi dengan rasa lapar, aktivitas, dan kebutuhan tubuh.",
                "Batasi konsumsi minuman berpemanis dan makanan ultra-proses secara proporsional.",
                "Jaga kecukupan cairan dan hindari pembatasan makan yang tidak diperlukan."
            ]
            activity = [
                "Pertahankan aktivitas aerobik yang disukai, seperti berjalan cepat, bersepeda, atau berenang.",
                "Sertakan latihan kekuatan secara teratur sesuai kemampuan.",
                "Kurangi waktu duduk terlalu lama dengan jeda bergerak sepanjang hari."
            ]
            focus = ["Pertahankan pola makan seimbang", "Jaga aktivitas fisik rutin", "Pantau kesehatan secara berkala"]
            consult = "Jika memiliki lingkar perut berlebih, riwayat penyakit, atau faktor risiko metabolik, pertimbangkan pemeriksaan kesehatan meskipun IMT berada pada rentang normal."
        elif bmi < 30:
            category = "Berat badan berlebih"
            emoji = "🍃"
            tone = "#F3EEDC"
            accent = "#8A7745"
            headline = "Mulai perubahan kebiasaan secara bertahap dan realistis."
            explanation = ("IMT berada pada rentang berat badan berlebih menurut klasifikasi dewasa WHO. "
                           "Perubahan kecil yang konsisten lebih bermanfaat daripada diet ketat dalam waktu singkat.")
            nutrition = [
                "Perhatikan ukuran porsi dan usahakan komposisi makan seimbang.",
                "Perbanyak sayur, buah utuh, dan sumber serat untuk membantu rasa kenyang.",
                "Pilih sumber protein yang sesuai dan batasi minuman tinggi gula.",
                "Catat pola makan beberapa hari untuk mengenali kebiasaan yang dapat diperbaiki."
            ]
            activity = [
                "Mulai dari berjalan kaki atau aktivitas berdampak rendah sesuai kemampuan.",
                "Tingkatkan durasi dan frekuensi aktivitas secara bertahap.",
                "Gabungkan aktivitas aerobik dengan latihan kekuatan jika tidak ada kontraindikasi."
            ]
            focus = ["Evaluasi porsi dan minuman berpemanis", "Tambah aktivitas secara bertahap", "Bangun rutinitas yang konsisten"]
            consult = "Pertimbangkan konsultasi tenaga kesehatan bila terdapat tekanan darah tinggi, gangguan gula darah, gangguan tidur, atau kondisi medis lain."
        else:
            category = "Obesitas"
            emoji = "🌳"
            tone = "#F2E4DF"
            accent = "#98614F"
            headline = "Utamakan pendekatan menyeluruh dan dukungan tenaga kesehatan."
            explanation = ("IMT berada pada rentang obesitas menurut klasifikasi dewasa WHO. Penilaian kesehatan "
                           "tidak cukup hanya dari IMT; faktor risiko, lingkar perut, riwayat kesehatan, dan kondisi individu perlu ikut dipertimbangkan.")
            nutrition = [
                "Bangun pola makan teratur dengan komposisi seimbang dan porsi yang sesuai.",
                "Utamakan sayur, buah utuh, sumber protein, dan makanan tinggi serat.",
                "Kurangi frekuensi minuman berpemanis dan makanan tinggi energi yang rendah zat gizi.",
                "Hindari diet sangat rendah kalori, puasa ekstrem, atau penggunaan produk pelangsing tanpa pengawasan."
            ]
            activity = [
                "Pilih aktivitas berdampak rendah seperti berjalan, bersepeda statis, atau berenang sesuai kondisi.",
                "Mulai dari durasi pendek lalu tingkatkan secara bertahap berdasarkan toleransi tubuh.",
                "Jika memiliki nyeri sendi, sesak, atau penyakit penyerta, diskusikan jenis latihan yang aman dengan tenaga kesehatan."
            ]
            focus = ["Bangun pola makan yang dapat dipertahankan", "Pilih aktivitas yang aman", "Evaluasi faktor risiko kesehatan bersama tenaga kesehatan"]
            consult = "Disarankan berkonsultasi dengan dokter atau ahli gizi untuk penilaian menyeluruh dan penyusunan target yang aman serta realistis."

        st.markdown(f"""
        <div style="background:linear-gradient(120deg,{tone} 0%,#FAF9F4 100%);border:1px solid {accent}33;border-radius:20px;padding:24px 26px;margin:8px 0 18px 0;">
            <div style="display:flex;align-items:center;gap:10px;margin-bottom:12px;">
                <span style="font-size:30px;">{emoji}</span>
                <span style="font-size:13px;letter-spacing:1.2px;text-transform:uppercase;font-weight:700;color:{accent};">HASIL PERSONAL</span>
            </div>
            <div style="font-size:27px;font-weight:750;color:#354139;line-height:1.2;">{category}</div>
            <div style="font-size:16px;font-weight:650;color:{accent};margin-top:10px;">{headline}</div>
            <div style="font-size:14px;line-height:1.65;color:#56635A;margin-top:8px;">{explanation}</div>
            <div style="display:flex;align-items:center;gap:12px;margin-top:18px;flex-wrap:wrap;">
                <div style="background:#FFFFFFCC;border-radius:12px;padding:10px 16px;">
                    <div style="font-size:11px;color:#6C786E;">INDEKS MASSA TUBUH</div>
                    <div style="font-size:23px;font-weight:750;color:#354139;">{bmi:.2f} <span style="font-size:12px;font-weight:500;">kg/m²</span></div>
                </div>
                <div style="font-size:12px;color:#68746A;max-width:310px;">Rekomendasi berikut disusun berdasarkan kategori IMT dari analisis terakhirmu.</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        left, right = st.columns(2, gap="medium")
        with left:
            st.markdown("""
            <div style="background:#F7F6F0;border:1px solid #E7E4D9;border-radius:17px;padding:18px 19px 12px;">
                <div style="font-size:20px;margin-bottom:5px;">🥗</div>
                <div style="font-size:18px;font-weight:700;color:#3C4A40;">Pola makan</div>
                <div style="font-size:12px;color:#7A8279;margin-top:3px;">Hal yang bisa diperhatikan setiap hari</div>
            </div>
            """, unsafe_allow_html=True)
            for i, item in enumerate(nutrition, 1):
                st.markdown(f"""
                <div style="display:flex;gap:11px;align-items:flex-start;padding:11px 3px;border-bottom:1px solid #ECEAE2;">
                    <span style="flex:0 0 25px;height:25px;border-radius:50%;background:#E5EDE2;color:#52765B;text-align:center;line-height:25px;font-size:12px;font-weight:700;">{i}</span>
                    <span style="font-size:14px;line-height:1.55;color:#465148;">{item}</span>
                </div>
                """, unsafe_allow_html=True)
        with right:
            st.markdown("""
            <div style="background:#F7F6F0;border:1px solid #E7E4D9;border-radius:17px;padding:18px 19px 12px;">
                <div style="font-size:20px;margin-bottom:5px;">🚶</div>
                <div style="font-size:18px;font-weight:700;color:#3C4A40;">Aktivitas fisik</div>
                <div style="font-size:12px;color:#7A8279;margin-top:3px;">Pilih gerakan yang sesuai kemampuan</div>
            </div>
            """, unsafe_allow_html=True)
            for i, item in enumerate(activity, 1):
                st.markdown(f"""
                <div style="display:flex;gap:11px;align-items:flex-start;padding:11px 3px;border-bottom:1px solid #ECEAE2;">
                    <span style="flex:0 0 25px;height:25px;border-radius:50%;background:#F0EBDD;color:#8A7745;text-align:center;line-height:25px;font-size:12px;font-weight:700;">{i}</span>
                    <span style="font-size:14px;line-height:1.55;color:#465148;">{item}</span>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("""
        <div style="margin-top:22px;margin-bottom:8px;">
            <div style="font-size:20px;font-weight:750;color:#39463D;">🎯 Fokus kebiasaanmu</div>
            <div style="font-size:13px;color:#788178;">Tandai langkah yang sudah atau ingin mulai kamu lakukan.</div>
        </div>
        """, unsafe_allow_html=True)
        for item in focus:
            st.checkbox(item, key=f"rec_{category}_{item}")

        st.markdown(f"""
        <div style="background:#F1F3EB;border-left:4px solid {accent};border-radius:12px;padding:15px 17px;margin-top:15px;">
            <div style="font-weight:700;color:#465348;margin-bottom:5px;">Perhatian kesehatan</div>
            <div style="font-size:14px;line-height:1.6;color:#59665C;">{consult}</div>
        </div>
        """, unsafe_allow_html=True)
        st.caption("Rekomendasi ini merupakan edukasi umum berdasarkan kategori IMT dewasa WHO, bukan diagnosis atau resep terapi. IMT tidak menggambarkan komposisi dan distribusi lemak tubuh serta perlu ditafsirkan bersama kondisi klinis.")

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
    st.markdown('<div class="oi-section">Edukasi kesehatan</div>', unsafe_allow_html=True)
    st.caption("Pilih topik untuk memahami konsep dasarnya. Perhitungan dan hasil personal tersedia pada menu fitur masing-masing.")

    tabs = st.tabs(["Obesitas", "IMT", "Energi", "Protein", "Aktivitas", "Machine Learning"])

    with tabs[0]:
        st.markdown("### Apa itu obesitas?")
        st.write(
            "Obesitas adalah kondisi penumpukan lemak tubuh berlebihan yang dapat meningkatkan "
            "risiko gangguan kesehatan. Kondisi ini bersifat multifaktorial dan tidak disebabkan "
            "oleh satu faktor saja."
        )
        st.markdown("**Faktor yang berperan**")
        st.markdown("""
        - Pola makan dan kebiasaan konsumsi.
        - Aktivitas fisik dan waktu sedentari.
        - Faktor genetik, biologis, dan hormonal.
        - Kualitas tidur, stres, obat, serta kondisi medis tertentu.
        - Lingkungan dan akses terhadap makanan maupun fasilitas aktivitas fisik.
        """)
        st.markdown("**Dampak kesehatan**")
        st.write(
            "Obesitas berkaitan dengan peningkatan risiko diabetes melitus tipe 2, hipertensi, "
            "dislipidemia, penyakit kardiovaskular, gangguan pernapasan saat tidur, dan masalah "
            "sendi. Risiko tiap individu tetap dipengaruhi faktor kesehatan lainnya."
        )
        st.info("Obesitas perlu dipahami sebagai kondisi kesehatan yang kompleks, bukan semata-mata persoalan kemauan pribadi.")

    with tabs[1]:
        st.markdown("### Indeks Massa Tubuh (IMT)")
        st.write(
            "IMT merupakan pengukuran sederhana untuk menilai berat badan relatif terhadap tinggi badan. "
            "Pada orang dewasa, IMT digunakan sebagai alat skrining awal, bukan diagnosis tunggal."
        )
        st.latex(r"\mathrm{IMT}=\frac{\mathrm{Berat\ badan\ (kg)}}{\mathrm{Tinggi\ badan\ (m)}^2}")
        st.markdown("**Kategori IMT dewasa menurut WHO**")
        st.table(pd.DataFrame([
            ["< 18,5", "Berat badan kurang"],
            ["18,5–24,9", "Rentang normal"],
            ["25,0–29,9", "Berat badan berlebih"],
            ["≥ 30,0", "Obesitas"],
        ], columns=["IMT (kg/m²)", "Kategori"]))
        st.markdown("**Hal yang perlu diperhatikan**")
        st.write(
            "IMT tidak membedakan massa lemak dan massa otot, serta tidak menunjukkan distribusi "
            "lemak tubuh. Interpretasinya perlu mempertimbangkan usia, populasi, dan kondisi individu."
        )
        st.caption("Aplikasi menggunakan kategori WHO dewasa sebagai interpretasi IMT yang terpisah dari keluaran model.")

    with tabs[2]:
        st.markdown("### BMR dan TDEE")
        st.write(
            "**BMR (Basal Metabolic Rate)** adalah estimasi energi yang digunakan tubuh saat istirahat "
            "untuk mempertahankan fungsi dasar. **TDEE (Total Daily Energy Expenditure)** adalah "
            "estimasi total energi yang dikeluarkan selama satu hari, termasuk aktivitas fisik."
        )
        st.markdown("**Hubungan BMR dan TDEE**")
        st.latex(r"\mathrm{TDEE}=\mathrm{BMR}\times\mathrm{faktor\ aktivitas}")
        st.write(
            "Faktor aktivitas memperkirakan tambahan energi dari kegiatan sehari-hari dan olahraga. "
            "Semakin tinggi aktivitas, umumnya semakin besar kebutuhan energi."
        )
        st.markdown("**Keseimbangan energi**")
        st.markdown("""
        - **Defisit:** asupan energi lebih rendah daripada pengeluaran energi.
        - **Maintenance:** asupan energi mendekati pengeluaran energi.
        - **Surplus:** asupan energi lebih tinggi daripada pengeluaran energi.
        """)
        st.caption("Estimasi BMR dan TDEE dapat berbeda dari kebutuhan aktual. Gunakan menu TDEE & Nutrisi untuk melihat simulasi perhitungan, bukan sebagai resep diet.")

    with tabs[3]:
        st.markdown("### Mengenal protein")
        st.write(
            "Protein merupakan zat gizi makro yang tersusun atas asam amino. Protein dibutuhkan "
            "untuk membangun dan memperbaiki jaringan serta mendukung berbagai fungsi tubuh."
        )
        st.markdown("**Fungsi protein**")
        st.markdown("""
        - Membantu pembentukan dan pemeliharaan otot serta jaringan.
        - Berperan dalam pembentukan enzim dan hormon.
        - Mendukung sistem kekebalan tubuh.
        - Membantu proses pemulihan dan perbaikan jaringan.
        """)
        st.markdown("**Dampak asupan tidak seimbang**")
        st.write(
            "Asupan yang kurang dalam jangka panjang dapat mengganggu pemeliharaan massa otot dan "
            "perbaikan jaringan. Asupan yang lebih tinggi tidak otomatis membentuk otot lebih besar "
            "dan dapat menambah asupan energi total. Individu dengan penyakit ginjal atau kondisi "
            "medis tertentu perlu berkonsultasi sebelum mengubah asupan protein."
        )
        st.markdown("**Sumber protein**")
        st.write("Hewani: telur, ikan, ayam, daging, susu. Nabati: tempe, tahu, kacang-kacangan, dan lentil.")
        st.caption("Kebutuhan protein berbeda pada setiap orang. Lihat menu TDEE & Nutrisi untuk simulasi gram protein; angka tersebut bukan klasifikasi kebutuhan universal.")

    with tabs[4]:
        st.markdown("### Aktivitas fisik")
        st.write(
            "Aktivitas fisik adalah setiap gerakan tubuh yang menggunakan energi. Aktivitas teratur "
            "mendukung kesehatan jantung, metabolisme, kekuatan otot dan tulang, serta kesehatan mental."
        )
        st.markdown("**Contoh aktivitas**")
        st.markdown("""
        - **Aerobik:** jalan cepat, bersepeda, berenang, atau menari.
        - **Penguatan otot:** latihan beban atau latihan menggunakan berat badan sendiri.
        - **Aktivitas harian:** berjalan kaki, menggunakan tangga, dan mengurangi waktu duduk.
        """)
        st.markdown("**Membangun kebiasaan aktif**")
        st.write(
            "Mulailah secara bertahap, pilih aktivitas yang disukai, sesuaikan dengan kemampuan, "
            "dan imbangi dengan tidur cukup serta pola makan seimbang."
        )
        st.caption("Jika memiliki penyakit kronis, keterbatasan gerak, atau keluhan saat beraktivitas, konsultasikan jenis aktivitas yang sesuai kepada tenaga kesehatan.")

    with tabs[5]:
        st.markdown("### Bagaimana machine learning bekerja?")
        st.write(
            "Machine learning merupakan metode komputasi yang mempelajari pola dari data untuk "
            "membantu menghasilkan prediksi atau klasifikasi."
        )
        st.markdown("**Random Forest secara sederhana**")
        st.markdown("""
        1. Model membangun sejumlah pohon keputusan dari data pelatihan.
        2. Setiap pohon memberikan hasil klasifikasi berdasarkan pola yang dipelajari.
        3. Hasil dari banyak pohon digabungkan untuk menentukan kelas akhir.
        """)
        st.markdown("**Dalam aplikasi ini**")
        st.write(
            "Model menggunakan jenis kelamin, usia, tinggi badan, dan berat badan untuk "
            "mengklasifikasikan data ke dalam kategori yang dipelajari dari dataset. IMT dihitung "
            "secara terpisah oleh aplikasi dan bukan fitur tambahan model."
        )
        st.info(
            "Hasil model bukan diagnosis dan bukan prediksi risiko obesitas di masa depan. "
            "Distribusi probabilitas merupakan keluaran model, bukan probabilitas klinis individual."
        )
        st.caption("Detail dataset, metrik evaluasi, feature importance, dan keterbatasan tersedia di menu Informasi Model.")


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
