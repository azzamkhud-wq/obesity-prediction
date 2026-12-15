import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go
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


def circular_metric(value, maximum, title, suffix="", color="#718875", subtitle=""):
    """Circular progress indicator; value is clamped only for display."""
    ratio = 0 if maximum <= 0 else max(0, min(float(value) / float(maximum), 1))
    fig = go.Figure(go.Pie(
        values=[ratio, 1-ratio],
        hole=0.78,
        sort=False,
        direction="clockwise",
        rotation=270,
        marker=dict(colors=[color, "#E8EDE5"]),
        textinfo="none",
        hoverinfo="skip"
    ))
    fig.update_layout(
        showlegend=False, height=205, margin=dict(l=8, r=8, t=8, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        annotations=[dict(
            text=f"<b>{value:,.1f}{suffix}</b><br><span style='font-size:11px;color:#758078'>{title}</span>",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=20, color="#303A34")
        )]
    )
    return fig

def bmi_gauge(bmi):
    # WHO adult BMI cut-offs: <18.5, 18.5–24.9, 25–29.9, >=30
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=float(bmi),
        number={"suffix": " kg/m²", "font": {"size": 28, "color": "#303A34"}},
        title={"text": "Indeks Massa Tubuh", "font": {"size": 15, "color": "#526B58"}},
        gauge={
            "axis": {"range": [0, 40], "tickvals": [0, 18.5, 25, 30, 40], "tickfont": {"size": 10}},
            "bar": {"color": "#526B58", "thickness": 0.24},
            "bgcolor": "#F7F6F0",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 18.5], "color": "#C7D6DF"},
                {"range": [18.5, 25], "color": "#B9C9AE"},
                {"range": [25, 30], "color": "#E4D29B"},
                {"range": [30, 40], "color": "#D7A095"}
            ],
            "threshold": {"line": {"color": "#303A34", "width": 3}, "thickness": 0.8, "value": float(bmi)}
        }
    ))
    fig.update_layout(height=245, margin=dict(l=22, r=22, t=48, b=8),
                      paper_bgcolor="rgba(0,0,0,0)", font={"color": "#303A34"})
    return fig

def circular_comparison(values, labels, colors, title, suffix):
    fig = go.Figure()
    for value, label, color in zip(values, labels, colors):
        fig.add_trace(go.Pie(
            values=[value, max(max(values)-value, 0.001)],
            hole=0.72, sort=False, direction="clockwise", rotation=270,
            marker=dict(colors=[color, "#E8EDE5"]),
            textinfo="none", hoverinfo="skip",
            domain={"x": [0.02 + labels.index(label)*0.33, 0.31 + labels.index(label)*0.33], "y": [0.12, 0.92]},
            showlegend=False
        ))
        fig.add_annotation(
            x=0.165 + labels.index(label)*0.33, y=0.52,
            text=f"<b>{value:,.0f}</b><br><span style='font-size:10px'>{suffix}</span>",
            showarrow=False, font={"size": 17, "color": "#303A34"}
        )
        fig.add_annotation(
            x=0.165 + labels.index(label)*0.33, y=0.04,
            text=label, showarrow=False, font={"size": 11, "color": "#526B58"}
        )
    fig.update_layout(
        title={"text": title, "x": 0.02, "font": {"size": 16, "color": "#303A34"}},
        height=245, margin=dict(l=0, r=0, t=42, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)"
    )
    return fig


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
        left, right = st.columns([1, 1])
        with left:
            st.markdown("#### Posisi IMT pada kategori dewasa")
            st.plotly_chart(bmi_gauge(result["IMT (kg/m²)"]), use_container_width=True, config={"displayModeBar": False})
            st.caption("Zona warna menunjukkan ambang IMT dewasa: kurang dari 18,5; 18,5–24,9; 25–29,9; dan ≥30 kg/m².")
        with right:
            st.markdown("#### Distribusi keluaran model")
            top = probs.sort_values("Probabilitas model (%)", ascending=False).head(5)
            fig_prob = go.Figure(go.Pie(
                labels=top["Kategori"], values=top["Probabilitas model (%)"],
                hole=0.62, marker=dict(colors=["#718875", "#A8B99F", "#D5B875", "#C98577", "#9BA99D"]),
                textinfo="percent", hovertemplate="%{label}<br>%{value:.2f}%<extra></extra>"
            ))
            fig_prob.update_layout(height=300, margin=dict(l=4,r=4,t=8,b=8),
                                   paper_bgcolor="rgba(0,0,0,0)", showlegend=True,
                                   legend=dict(font=dict(size=10)))
            st.plotly_chart(fig_prob, use_container_width=True, config={"displayModeBar": False})
            st.caption("Lingkaran menampilkan lima kelas dengan nilai tertinggi. Nilai adalah keluaran model, bukan probabilitas klinis individual.")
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
        energy_values = [max(n["TDEE"]-425, 0), n["TDEE"], n["TDEE"]+425]
        st.plotly_chart(
            circular_comparison(
                energy_values,
                ["Defisit", "Maintenance", "Surplus"],
                ["#B9C9AE", "#718875", "#D5B875"],
                "Perbandingan target energi harian", "kkal"
            ),
            use_container_width=True, config={"displayModeBar": False}
        )
        st.caption("Lingkaran membandingkan titik tengah simulasi: TDEE −425 kkal, TDEE, dan TDEE +425 kkal. Rentang yang digunakan aplikasi tetap ditampilkan pada tabel.")
        st.dataframe(pd.DataFrame([
            ["Defisit", n["Defisit (TDEE − 350 sampai 500)"]],
            ["Maintenance", n["Maintenance"]],
            ["Surplus", n["Surplus (TDEE + 350 sampai 500)"]]
        ], columns=["Strategi", "Estimasi kalori"]), hide_index=True, use_container_width=True)
        st.markdown("#### Estimasi kebutuhan protein")
        protein_values = [
            float(n["Protein 1,2 g/kg"].split()[0]),
            float(n["Protein 1,5 g/kg"].split()[0]),
            float(n["Protein 2,0 g/kg"].split()[0])
        ]
        st.plotly_chart(
            circular_comparison(
                protein_values,
                ["1,2 g/kg", "1,5 g/kg", "2,0 g/kg"],
                ["#B9C9AE", "#718875", "#D5B875"],
                "Simulasi target protein harian", "gram"
            ),
            use_container_width=True, config={"displayModeBar": False}
        )
        protein_df = pd.DataFrame({
            "Skenario": ["1,2 g/kg", "1,5 g/kg", "2,0 g/kg"],
            "Protein (gram/hari)": protein_values,
            "Penjelasan": [
                "Skenario dasar untuk kebutuhan umum pada sebagian orang dewasa",
                "Skenario lebih tinggi yang dapat relevan pada aktivitas/tujuan tertentu",
                "Skenario tinggi; perlu mempertimbangkan kondisi, tujuan, dan sumber protein"
            ]
        })
        st.dataframe(protein_df, hide_index=True, use_container_width=True)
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
    st.markdown('<div class="oi-section">Pusat edukasi kesehatan</div>', unsafe_allow_html=True)
    st.write("Materi singkat untuk memahami antropometri, obesitas, kebutuhan energi, protein, dan cara membaca hasil aplikasi.")
    topics = st.tabs(["Obesitas", "IMT", "Energi", "Protein", "Aktivitas", "Machine Learning"])

    with topics[0]:
        st.markdown("### Memahami obesitas")
        st.write("Obesitas merupakan kondisi penumpukan lemak tubuh berlebihan atau abnormal yang dapat berdampak pada kesehatan. Penyebabnya multifaktorial, melibatkan interaksi asupan dan pengeluaran energi, faktor biologis, genetik, lingkungan, perilaku, tidur, obat-obatan, dan kondisi sosial.")
        st.markdown("**Mengapa perlu diperhatikan?**")
        st.markdown("""
        - **Metabolik:** berkaitan dengan peningkatan risiko resistensi insulin dan diabetes melitus tipe 2.
        - **Kardiovaskular:** dapat berhubungan dengan hipertensi, dislipidemia, dan penyakit kardiovaskular.
        - **Muskuloskeletal:** beban mekanis dan proses inflamasi dapat memperberat keluhan sendi pada sebagian orang.
        - **Respirasi dan tidur:** dapat berkaitan dengan obstructive sleep apnea.
        """)
        st.info("Berat badan bukan satu-satunya penentu kesehatan. Penilaian perlu mempertimbangkan lingkar pinggang, komposisi tubuh, riwayat kesehatan, dan pemeriksaan klinis.")

    with topics[1]:
        st.markdown("### Indeks Massa Tubuh (IMT)")
        st.write("IMT adalah indikator skrining yang membandingkan berat badan dengan kuadrat tinggi badan.")
        st.latex(r"IMT = \\frac{Berat\\ badan\\ (kg)}{Tinggi\\ badan\\ (m)^2}")
        bmi_table = pd.DataFrame([
            ["<18,5", "Berat badan kurang", "Dapat berkaitan dengan asupan yang tidak mencukupi atau kondisi kesehatan tertentu."],
            ["18,5–24,9", "Rentang normal", "Rentang rujukan populasi dewasa; tetap bukan jaminan bebas risiko."],
            ["25,0–29,9", "Berat badan berlebih", "Dapat berkaitan dengan peningkatan risiko metabolik pada sebagian orang."],
            ["≥30,0", "Obesitas", "Perlu penilaian risiko dan kondisi kesehatan secara menyeluruh."]
        ], columns=["IMT (kg/m²)", "Kategori dewasa", "Makna umum"])
        st.dataframe(bmi_table, hide_index=True, use_container_width=True)
        if st.session_state.latest_result:
            current_bmi = st.session_state.latest_result["IMT (kg/m²)"]
            st.markdown("#### IMT dari analisis terakhir")
            st.plotly_chart(bmi_gauge(current_bmi), use_container_width=True, config={"displayModeBar": False})
            st.caption(f"IMT {current_bmi:.2f} kg/m² — {bmi_interpretation(current_bmi)}.")
        st.warning("IMT tidak mengukur lemak tubuh secara langsung, tidak membedakan massa otot dan lemak, serta tidak menunjukkan distribusi lemak. Ambang ini ditujukan untuk klasifikasi skrining orang dewasa dan tidak digunakan untuk anak-anak.")

    with topics[2]:
        st.markdown("### BMR, TDEE, dan keseimbangan energi")
        st.write("BMR (Basal Metabolic Rate) memperkirakan energi untuk fungsi dasar tubuh saat istirahat. TDEE (Total Daily Energy Expenditure) memperkirakan total energi yang dikeluarkan dalam sehari, termasuk aktivitas.")
        st.latex(r"TDEE = BMR \\times Faktor\\ aktivitas")
        st.markdown("**Mifflin–St Jeor yang digunakan aplikasi**")
        st.latex(r"BMR_{pria}=10W+6.25H-5A+5")
        st.latex(r"BMR_{wanita}=10W+6.25H-5A-161")
        st.caption("W = berat badan (kg), H = tinggi badan (cm), A = usia (tahun). Hasil merupakan estimasi, bukan pengukuran langsung metabolisme.")
        energy_info = pd.DataFrame([
            ["Defisit energi", "Asupan lebih rendah daripada TDEE", "Berat badan dapat menurun bila berlangsung konsisten; defisit terlalu besar dapat meningkatkan risiko kelelahan dan kehilangan massa bebas lemak."],
            ["Maintenance", "Asupan mendekati TDEE", "Membantu mempertahankan berat badan, dengan variasi harian yang wajar."],
            ["Surplus energi", "Asupan lebih tinggi daripada TDEE", "Dapat mendukung peningkatan berat badan; hasilnya dipengaruhi latihan, komposisi asupan, dan kondisi individu."]
        ], columns=["Strategi", "Pengertian", "Dampak umum"])
        st.dataframe(energy_info, hide_index=True, use_container_width=True)
        st.info("Simulasi defisit/surplus 350–500 kkal pada aplikasi adalah contoh edukasi, bukan resep diet individual. Persamaan ini tidak ditujukan otomatis untuk anak, kehamilan, menyusui, atau kondisi medis tertentu.")

    with topics[3]:
        st.markdown("### Protein: kurang, cukup, dan berlebihan")
        st.write("Protein menyediakan asam amino untuk membangun dan memperbaiki jaringan, mempertahankan massa otot, serta membentuk enzim, hormon, dan komponen sistem imun.")
        protein_states = pd.DataFrame([
            ["Asupan kurang", "Jika berlangsung lama, dapat mengganggu pemeliharaan dan perbaikan jaringan, berkontribusi pada kehilangan massa otot, pemulihan lebih lambat, dan malnutrisi terutama bila energi total juga kurang."],
            ["Asupan mencukupi", "Mendukung pemeliharaan otot, perbaikan jaringan, pembentukan enzim dan hormon, serta fungsi imun bersama asupan energi dan zat gizi lain yang memadai."],
            ["Asupan berlebihan", "Tidak otomatis membentuk otot lebih banyak. Dapat menambah asupan energi dan menggantikan ruang untuk serat atau zat gizi lain. Perlu kehati-hatian pada penyakit ginjal atau kondisi medis tertentu."]
        ], columns=["Kondisi asupan", "Penjelasan"])
        st.dataframe(protein_states, hide_index=True, use_container_width=True)
        st.markdown("**Sumber protein:** ikan, telur, ayam, daging tanpa lemak, susu dan olahannya, tahu, tempe, kacang-kacangan.")
        st.write("Aplikasi menampilkan simulasi 1,2; 1,5; dan 2,0 gram/kg berat badan. Angka ini bukan label kurang–cukup–berlebihan dan bukan batas universal. Kebutuhan dipengaruhi usia, aktivitas, tujuan, kualitas diet, serta kondisi kesehatan.")
        st.warning("Pada individu dengan obesitas, mengalikan berat badan aktual dengan angka tinggi dapat menghasilkan estimasi yang terlalu besar. Penentuan berat badan acuan perlu mempertimbangkan kondisi individu bersama ahli gizi/dokter.")

    with topics[4]:
        st.markdown("### Aktivitas fisik dan pengelolaan berat badan")
        st.write("Aktivitas fisik membantu kesehatan kardiometabolik, kebugaran, kekuatan otot, kesehatan tulang, tidur, dan kesejahteraan. Pengelolaan berat badan sebaiknya menggabungkan pola makan seimbang, aktivitas yang dapat dipertahankan, tidur cukup, dan perubahan perilaku.")
        st.markdown("""
        - Mulai dari aktivitas yang realistis dan tingkatkan bertahap.
        - Kombinasikan aktivitas aerobik dengan latihan penguatan otot sesuai kemampuan.
        - Pilih pola makan beragam: sayur, buah, sumber protein, biji-bijian, dan cairan yang cukup.
        - Hindari target ekstrem dan evaluasi perubahan berdasarkan tren, bukan fluktuasi satu hari.
        """)
        st.caption("Orang dengan penyakit kronis, nyeri, atau keterbatasan fisik sebaiknya menyesuaikan aktivitas bersama tenaga kesehatan.")

    with topics[5]:
        st.markdown("### Bagaimana machine learning bekerja?")
        st.write("Aplikasi menggunakan algoritma Random Forest, yaitu gabungan banyak pohon keputusan. Setiap pohon memberikan prediksi, kemudian hasil dari seluruh pohon digabungkan untuk menentukan kelas keluaran.")
        st.markdown("**Alur sederhana aplikasi**")
        st.markdown("""
        1. Pengguna memasukkan jenis kelamin, usia, tinggi badan, dan berat badan.
        2. Data diproses oleh model yang telah dilatih.
        3. Model menghasilkan kelas obesitas dan distribusi skor/probabilitas antar kelas.
        4. Aplikasi menghitung IMT secara terpisah menggunakan rumus berat badan dibagi tinggi badan kuadrat.
        """)
        st.warning("Model bukan alat diagnosis dan bukan prediksi risiko obesitas di masa depan. Dataset pelatihan berasal dari Meksiko, Peru, dan Kolombia; hasilnya belum tervalidasi sebagai alat klinis pada populasi Indonesia. Kategori target dataset juga berkaitan erat dengan IMT.")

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
        st.caption("Feature importance menunjukkan kontribusi relatif fitur dalam prediksi model pada dataset ini, bukan hubungan sebab-akibat atau bukti bahwa fitur tersebut menyebabkan obesitas.")
    except Exception:
        st.info("Feature importance tidak tersedia dari artefak model.")
    with st.expander("Classification report"):
        st.text(metrics.get("classification_report", "Tidak tersedia."))
    st.warning("Dataset berasal dari individu di Meksiko, Peru, dan Kolombia, bukan sampel representatif Indonesia. Label target berkaitan erat dengan IMT yang dihitung dari tinggi dan berat badan. Karena itu, model mengklasifikasikan kategori pada dataset dan bukan memprediksi kejadian obesitas di masa depan. Model belum tervalidasi untuk diagnosis atau keputusan klinis.")
    st.caption("Prototipe demonstrasi akademik. Jangan gunakan sebagai pengganti penilaian tenaga kesehatan.")

st.divider()
st.caption("Obesity Intelligence • Prototipe project akhir Teknologi Kedokteran • Sage & Cream • Circular Dashboard V4")
