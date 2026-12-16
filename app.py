import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go
from pathlib import Path
from datetime import datetime, timezone
from io import BytesIO
import json
import html
import base64

APP_DIR = Path(__file__).parent
ASSET_DIR = APP_DIR / "assets"
LOGO_PATH = ASSET_DIR / "logo_obesity_intelligence.png"
ICON_PATH = ASSET_DIR / "logo_icon.png"

MARK_PATH = ASSET_DIR / "logo_mark.png"

def image_data_uri(path):
    """Return a local image as a data URI for reliable placement inside HTML layouts."""
    try:
        suffix = path.suffix.lower().replace(".", "")
        mime = "jpeg" if suffix in ("jpg", "jpeg") else suffix
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:image/{mime};base64,{encoded}"
    except Exception:
        return ""


st.set_page_config(
    page_title="Obesity Intelligence",
    page_icon=str(ICON_PATH) if ICON_PATH.exists() else "🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = APP_DIR / "obesity_rf_model.joblib"

# -------------------- THEME --------------------
st.markdown("""
<style>
:root { --sage:#6E8A68; --sage-dark:#244F38; --sage-deep:#183D2B; --sage-light:#E8EEDF; --cream:#FAF8F0; --ink:#20352A; --muted:#6E796F; --line:#E5E6D9; --card:#FFFDF7; }
.stApp { background:var(--cream); color:var(--ink); }
[data-testid="stHeader"] { background:rgba(250,248,240,.92); }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#1D4A32 0%,#28583B 100%); border-right:1px solid #173D2A; }
[data-testid="stSidebar"] * { color:#F8F8EF !important; }
[data-testid="stSidebar"] [data-testid="stImage"] img { max-width:150px; display:block; margin:8px auto 10px; border-radius:18px; }
[data-testid="stSidebar"] [data-testid="stRadio"] > label { color:#DCE8D8 !important; font-size:11px; font-weight:750; letter-spacing:1.3px; text-transform:uppercase; }
[data-testid="stSidebar"] [role="radiogroup"] { gap:7px; }
[data-testid="stSidebar"] [role="radiogroup"] label { background:rgba(255,255,255,.055); border:1px solid rgba(255,255,255,.08); border-radius:11px; padding:9px 12px; transition:all .18s ease; }
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background:rgba(255,255,255,.14); }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { background:#DCE8C5; border-color:#DCE8C5; }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) * { color:#21452F !important; font-weight:750; }
[data-testid="stSidebar"] hr { border-color:rgba(255,255,255,.18); }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color:#D5E1D1 !important; }
.oi-name { color:#FFFFFF; font-size:19px;font-weight:800;letter-spacing:.15px; }
.oi-sub { color:#D5E1D1;font-size:11px;margin-top:4px; }
.oi-welcome {
  background:linear-gradient(120deg,#F1F1E5 0%,#FFFDF6 100%);
  border:1px solid #E2E5D8; border-radius:24px; padding:30px 32px;
  min-height:220px; display:flex; flex-direction:column; justify-content:center;
  position:relative; overflow:hidden; isolation:isolate;
}
.oi-welcome:before, .oi-welcome:after {
  content:""; position:absolute; z-index:-1; pointer-events:none;
  width:150px; height:72px; background:#DCE8CC; opacity:.9;
  border-radius:100% 0 100% 0; transform:rotate(-18deg);
}
.oi-welcome:before { top:-28px; right:-35px; }
.oi-welcome:after { bottom:-42px; left:-30px; width:175px; height:82px; background:#B9D0A8; transform:rotate(18deg); }
.oi-welcome h1, .oi-welcome p, .oi-welcome .oi-eyebrow { position:relative; z-index:1; }

.stApp:before {
  content:""; position:fixed; inset:0; pointer-events:none; z-index:0; opacity:.23;
  background:
    radial-gradient(ellipse 220px 95px at 100% 8%, #D8E5C8 0 48%, transparent 50%),
    radial-gradient(ellipse 170px 75px at 0% 88%, #C6D9B8 0 48%, transparent 50%),
    radial-gradient(ellipse 125px 55px at 97% 58%, #E4EBD8 0 48%, transparent 50%);
}
.main .block-container { position:relative; z-index:1; padding-top:2rem; padding-bottom:3rem; max-width:1500px; }
[data-testid="stSidebar"] [data-testid="stImage"] img {
  width:132px; height:132px; object-fit:contain; border-radius:24px;
  background:#FAF8F0; padding:7px; box-shadow:0 8px 24px rgba(0,0,0,.12);
}
.oi-brand-panel {
  position:relative; overflow:hidden; min-height:320px; border-radius:26px;
  background:linear-gradient(145deg,#F4F2E6 0%,#FFFDF7 58%,#E8EEDF 100%);
  border:1px solid #E0E5D7; display:flex; align-items:center; justify-content:center;
  padding:24px; box-shadow:0 12px 32px rgba(41,72,48,.07);
}
.oi-brand-panel:before,.oi-brand-panel:after {
  content:""; position:absolute; border-radius:100% 0 100% 0; pointer-events:none;
  background:#BFD3AE; opacity:.75; transform:rotate(-25deg);
}
.oi-brand-panel:before { width:190px;height:95px;top:-42px;left:-52px; }
.oi-brand-panel:after { width:210px;height:100px;bottom:-48px;right:-48px;background:#D6E2C8;transform:rotate(22deg); }
.oi-brand-panel img { position:relative; z-index:1; width:100%; max-width:265px; filter:drop-shadow(0 8px 10px rgba(38,67,43,.08)); }
.oi-welcome { box-shadow:0 12px 32px rgba(41,72,48,.07); }
.oi-welcome:before { width:190px;height:92px;top:-36px;right:-35px;background:#C9DAB9; }
.oi-welcome:after { width:220px;height:105px;bottom:-48px;left:-38px;background:#AFC99E; }
.oi-section { font-size:23px; letter-spacing:-.35px; }
.oi-feature {
  position:relative; overflow:hidden; min-height:188px; padding:22px 20px 20px;
  border-radius:20px; box-shadow:0 8px 24px rgba(37,66,43,.055);
  transition:transform .18s ease, box-shadow .18s ease;
}
.oi-feature:after {
  content:""; position:absolute; width:105px;height:65px;right:-30px;top:-25px;
  border-radius:100% 0 100% 0;background:var(--feature-accent,#E1EAD8);opacity:.72;
  transform:rotate(-20deg);
}
.oi-feature:hover { transform:translateY(-4px); box-shadow:0 14px 28px rgba(37,66,43,.10); }
.oi-feature-icon {
  position:relative; z-index:1; display:flex; align-items:center; justify-content:center;
  width:48px;height:48px;border-radius:15px;background:var(--feature-icon-bg,#E8EEDF);
  color:#315B3C;font-size:26px;margin-bottom:17px;
}
.oi-feature-title { position:relative;z-index:1;font-size:16px;margin-bottom:8px; }
.oi-feature-desc { position:relative;z-index:1;font-size:12.5px;line-height:1.65; }
.oi-insight-band {
  position:relative;overflow:hidden;border-radius:22px;padding:22px 26px;
  background:linear-gradient(105deg,#244F38,#47744D);color:#F9F8EF;
  box-shadow:0 10px 25px rgba(36,79,56,.15);
}
.oi-insight-band:after {
  content:"";position:absolute;width:180px;height:90px;right:-25px;bottom:-35px;
  border-radius:100% 0 100% 0;background:#AFC99E;opacity:.35;transform:rotate(18deg);
}
.oi-insight-title {font-size:17px;font-weight:800;color:#fff;margin-bottom:5px;}
.oi-insight-copy {font-size:12.5px;line-height:1.6;color:#E7EEDF;}
.oi-step {
  background:#FFFDF7;border:1px solid #E5E6D9;border-radius:15px;padding:15px;
  min-height:92px;box-shadow:0 4px 14px rgba(37,66,43,.035);
}
.oi-step-num {font-size:11px;font-weight:800;color:#78916D;letter-spacing:1px;}
.oi-step-title {font-size:13px;font-weight:800;color:#294C34;margin-top:5px;}
.oi-step-desc {font-size:11px;color:#758078;margin-top:3px;}

.oi-eyebrow { color:#64805D;font-size:11px;letter-spacing:1.7px;text-transform:uppercase;font-weight:800; }
.oi-welcome h1 { color:#193F2C;font-size:34px;line-height:1.15;margin:9px 0 10px; }
.oi-welcome p { color:#637267;font-size:15px;line-height:1.65;margin:0; }
.oi-section { color:#203F2C;font-size:22px;font-weight:800;margin:10px 0 5px; }
.oi-feature { background:#FFFDF7; border:1px solid #E5E6D9; border-radius:18px; padding:20px 20px 18px; min-height:145px; box-shadow:0 4px 14px rgba(37,66,43,.035); }
.oi-feature-icon { font-size:25px; margin-bottom:10px; }
.oi-feature-title { color:#234B33;font-size:16px;font-weight:800;margin-bottom:6px; }
.oi-feature-desc { color:#718075;font-size:12px;line-height:1.55; }
div[data-testid="stMetric"] { background:#FFFDF7;border:1px solid #E5E6D9;border-radius:16px;padding:15px 16px; box-shadow:0 3px 12px rgba(37,66,43,.035); }
.stButton>button,.stDownloadButton>button,.stFormSubmitButton>button { background:#47744D;color:#fff;border:1px solid #47744D;border-radius:11px;font-weight:700; }
.stButton>button:hover,.stDownloadButton>button:hover,.stFormSubmitButton>button:hover { background:#244F38;color:#fff;border-color:#244F38; }
.stTabs [aria-selected="true"] { color:#315D3D !important; }
hr { border-color:#E5E6D9; }

/* GLOBAL BOTANICAL DESIGN — bold leaf shapes and soft waves on EVERY page */
.main .block-container {
  position:relative; z-index:1; max-width:1500px;
  padding-top:2rem; padding-bottom:3.2rem;
}
.stApp {
  background-color:#FAF8F0;
  background-image:
    radial-gradient(ellipse 260px 105px at 100% 0%, rgba(190,211,174,.34) 0 55%, transparent 56%),
    radial-gradient(ellipse 210px 92px at 0% 100%, rgba(190,211,174,.28) 0 55%, transparent 56%),
    radial-gradient(ellipse 150px 68px at 100% 58%, rgba(220,232,207,.30) 0 55%, transparent 56%),
    radial-gradient(ellipse 170px 74px at 0% 38%, rgba(225,234,216,.24) 0 55%, transparent 56%);
  background-attachment:fixed;
}
.main .block-container:before,
.main .block-container:after {
  content:""; position:fixed; pointer-events:none; z-index:0;
  width:210px;height:98px;border-radius:100% 0 100% 0;
  background:linear-gradient(135deg,#DCE8CF 0%,#B7CEA6 100%);
  opacity:.48;filter:blur(.15px);
}
.main .block-container:before {
  top:105px;right:-95px;transform:rotate(-25deg);
  box-shadow:-44px 58px 0 -18px rgba(157,188,139,.55),-83px 108px 0 -35px rgba(205,221,190,.75);
}
.main .block-container:after {
  bottom:28px;left:-105px;transform:rotate(25deg);
  box-shadow:44px -58px 0 -18px rgba(157,188,139,.48),83px -108px 0 -35px rgba(205,221,190,.68);
}
.main .block-container > div { position:relative; z-index:1; }
h1,h2,h3 { color:#244F38 !important; letter-spacing:-.35px; }
h2, h3 { position:relative; }
[data-testid="stForm"], [data-testid="stExpander"], [data-testid="stTabs"],
[data-testid="stDataFrame"], [data-testid="stTable"], [data-testid="stPlotlyChart"],
[data-testid="stAlert"] {
  border-radius:17px !important;
}
[data-testid="stForm"] {
  background:rgba(255,253,247,.82);border:1px solid #E5E6D9;
  padding:20px 22px 16px;box-shadow:0 6px 20px rgba(37,66,43,.035);
}
[data-testid="stExpander"] {
  background:#FFFDF7;border:1px solid #E5E6D9;overflow:hidden;
}
[data-testid="stTabs"] {
  background:rgba(255,253,247,.72);border:1px solid #E5E6D9;
  padding:10px 14px 14px;box-shadow:0 5px 18px rgba(37,66,43,.035);
}
[data-testid="stTabs"] button[role="tab"] {
  border-radius:10px;padding:8px 13px;color:#58705A;
}
[data-testid="stTabs"] button[aria-selected="true"] {
  background:#E6EDDF;color:#244F38 !important;font-weight:750;
}
[data-testid="stDataFrame"],[data-testid="stTable"] {
  background:#FFFDF7;border:1px solid #E5E6D9;padding:7px;
}
[data-testid="stAlert"] { border:1px solid #E2E7D9; }
[data-testid="stMetric"] {
  background:#FFFDF7;border:1px solid #E5E6D9;border-radius:17px;
  padding:16px 18px;box-shadow:0 6px 18px rgba(37,66,43,.04);
}
[data-testid="stTextInput"] input,[data-testid="stNumberInput"] input,
[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
[data-testid="stTextArea"] textarea {
  background:#FFFDF7;border-radius:10px;border-color:#DDE4D7;
}
[data-testid="stCheckbox"] label,[data-testid="stRadio"] label { color:#344B39; }
[data-testid="stProgressBar"] > div > div { background:#6E8A68; }
[data-testid="stCaptionContainer"] p { color:#778178; }
.stDownloadButton>button { background:#E7EEDF;color:#244F38;border:1px solid #D6E2CE; }
.stDownloadButton>button:hover { background:#D7E4CD;color:#244F38;border-color:#C4D5B9; }
.oi-page-intro {
  position:relative;overflow:hidden;border-radius:21px;padding:21px 25px;margin:2px 0 20px;
  min-height:82px;
  background:linear-gradient(110deg,#F0F2E7 0%,#FFFDF7 62%,#F5F5E9 100%);
  border:1px solid #E1E6D9;box-shadow:0 7px 20px rgba(37,66,43,.045);
}
.oi-page-intro:before,.oi-page-intro:after {
  content:"";position:absolute;pointer-events:none;border-radius:100% 0 100% 0;
}
.oi-page-intro:before {
  width:145px;height:70px;right:-26px;top:-30px;
  background:#C7D9B8;opacity:.72;transform:rotate(-18deg);
  box-shadow:-36px 42px 0 -15px #AFC99E;
}
.oi-page-intro:after {
  width:175px;height:65px;left:-75px;bottom:-49px;
  background:#DDE8D1;opacity:.85;transform:rotate(18deg);
}
.oi-page-intro p { margin:0;color:#6F7B70;font-size:13px;line-height:1.6;position:relative;z-index:1; }
.oi-page-intro strong { color:#244F38; }
.oi-brand-panel { display:flex;align-items:center;justify-content:center; }
.oi-brand-panel img { display:block;width:100%;max-width:275px;height:auto; }


/* ===== OBESITY INTELLIGENCE — FULL BOTANICAL VISUAL SYSTEM ===== */
:root {
  --oi-forest:#1F4B34;
  --oi-forest-2:#2D6040;
  --oi-sage:#77936D;
  --oi-sage-mid:#AFC79F;
  --oi-sage-pale:#DCE8D0;
  --oi-cream:#FAF8F0;
  --oi-paper:#FFFDF7;
  --oi-line:#E4E7DA;
  --oi-ink:#203B2A;
}
/* Cream canvas with layered botanical corners on every page */
.stApp {
  background-color:var(--oi-cream) !important;
  background-image:
    radial-gradient(ellipse 250px 118px at 100% 0%, rgba(190,211,174,.58) 0 58%, transparent 59%),
    radial-gradient(ellipse 195px 92px at 0% 100%, rgba(190,211,174,.46) 0 58%, transparent 59%),
    radial-gradient(ellipse 150px 72px at 100% 54%, rgba(220,232,207,.45) 0 58%, transparent 59%),
    radial-gradient(ellipse 160px 75px at 0% 40%, rgba(220,232,207,.30) 0 58%, transparent 59%) !important;
  background-attachment:fixed !important;
}
.main .block-container {
  max-width:1500px !important;
  padding-top:2.1rem !important;
  padding-bottom:3.5rem !important;
  position:relative;
  isolation:isolate;
}
/* Large leaf silhouettes: decorative but kept behind readable content */
.main .block-container:before,
.main .block-container:after {
  content:"";
  position:fixed;
  pointer-events:none;
  z-index:-1;
  display:block;
  width:230px;
  height:112px;
  border-radius:100% 0 100% 0;
  background:linear-gradient(135deg,#DDE9D2 0%,#B5CCA5 72%,#A7C197 100%);
  opacity:.62;
  filter:drop-shadow(0 7px 12px rgba(67,103,66,.06));
}
.main .block-container:before {
  top:112px;
  right:-112px;
  transform:rotate(-24deg);
  box-shadow:
    -42px 56px 0 -19px rgba(166,194,150,.82),
    -84px 108px 0 -40px rgba(216,230,205,.95);
}
.main .block-container:after {
  bottom:22px;
  left:-118px;
  transform:rotate(24deg);
  box-shadow:
    43px -57px 0 -18px rgba(166,194,150,.78),
    88px -110px 0 -39px rgba(216,230,205,.94);
}
.main .block-container > div { position:relative; z-index:1; }
/* Botanical section headers across every page */
.oi-page-intro {
  position:relative !important;
  overflow:hidden !important;
  isolation:isolate;
  border:1px solid #E0E6D8 !important;
  border-radius:23px !important;
  padding:23px 28px !important;
  margin:2px 0 22px !important;
  min-height:98px;
  background:linear-gradient(112deg,#EEF2E6 0%,#FFFDF7 62%,#F3F4E9 100%) !important;
  box-shadow:0 9px 26px rgba(43,75,48,.055) !important;
}
.oi-page-intro:before,
.oi-page-intro:after {
  content:"";
  position:absolute;
  pointer-events:none;
  z-index:-1;
  border-radius:100% 0 100% 0;
}
.oi-page-intro:before {
  width:178px;height:86px;right:-35px;top:-39px;
  background:linear-gradient(135deg,#D5E3C8,#AFC99E);
  transform:rotate(-20deg);
  box-shadow:-37px 45px 0 -16px #BBD2AD;
  opacity:.9;
}
.oi-page-intro:after {
  width:190px;height:78px;left:-88px;bottom:-54px;
  background:#DDE8D2;transform:rotate(18deg);opacity:.95;
}
.oi-page-intro p {
  margin:0 !important;max-width:82%;
  color:#647365 !important;font-size:13px;line-height:1.65;
  position:relative;z-index:2;
}
.oi-page-intro strong {
  display:inline-block;color:#214B33 !important;
  font-size:22px;line-height:1.25;margin-bottom:4px;
}
/* Sidebar: clean dark-green brand panel, no notice box */
[data-testid="stSidebar"] {
  background:linear-gradient(180deg,#1D4A32 0%,#24583B 58%,#1D4A32 100%) !important;
  border-right:1px solid #173D2A !important;
}
[data-testid="stSidebar"] [data-testid="stImage"] img {
  width:142px !important;height:142px !important;object-fit:contain !important;
  background:#FAF8F0 !important;border-radius:22px !important;padding:8px !important;
  box-shadow:0 9px 25px rgba(0,0,0,.15) !important;
}
.oi-name {font-size:19px !important;letter-spacing:.1px;}
.oi-sub {font-size:11px !important;opacity:.88;}
[data-testid="stSidebar"] [role="radiogroup"] label {
  border-radius:12px !important;
  padding:10px 12px !important;
  border:1px solid rgba(255,255,255,.10) !important;
  background:rgba(255,255,255,.055) !important;
  margin:3px 0 !important;
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
  background:#DDE9C9 !important;border-color:#DDE9C9 !important;
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) * {
  color:#21452F !important;font-weight:800 !important;
}
/* Dashboard hero and brand panel: same botanical language as reference */
.oi-brand-panel {
  min-height:330px !important;
  border-radius:27px !important;
  border:1px solid #DFE5D7 !important;
  background:linear-gradient(145deg,#F3F1E6 0%,#FFFDF7 60%,#E8EEDF 100%) !important;
  box-shadow:0 12px 32px rgba(41,72,48,.075) !important;
}
.oi-brand-panel:before {
  width:210px !important;height:105px !important;
  background:#C9DDBB !important;opacity:.92 !important;
}
.oi-brand-panel:after {
  width:235px !important;height:112px !important;
  background:#B7CEA7 !important;opacity:.85 !important;
}
.oi-brand-panel img {
  max-width:285px !important;max-height:260px;object-fit:contain;
}
.oi-welcome {
  min-height:330px !important;
  border-radius:27px !important;
  padding:38px 40px !important;
  border:1px solid #E0E6D8 !important;
  background:linear-gradient(115deg,#F5F4E9 0%,#FFFDF7 65%,#F0F2E6 100%) !important;
  box-shadow:0 12px 32px rgba(41,72,48,.065) !important;
}
.oi-welcome:before {
  width:220px !important;height:108px !important;right:-40px !important;top:-43px !important;
  background:#C6D9B6 !important;opacity:.95 !important;
  box-shadow:-42px 52px 0 -17px #AEC89D;
}
.oi-welcome:after {
  width:245px !important;height:116px !important;left:-50px !important;bottom:-62px !important;
  background:#B4CCA4 !important;opacity:.9 !important;
}
.oi-welcome h1 {font-size:clamp(30px,3vw,42px) !important;color:#1F4931 !important;}
.oi-section {font-size:23px !important;color:#214B33 !important;margin-top:12px !important;}
/* Consistent cards, forms, charts, tables and controls on all feature pages */
[data-testid="stMetric"] {
  background:#FFFDF7 !important;border:1px solid #E3E7DA !important;
  border-radius:19px !important;padding:17px 19px !important;
  box-shadow:0 7px 20px rgba(43,75,48,.045) !important;
}
.oi-feature,.oi-card,.oi-step {
  border:1px solid #E2E7DA !important;border-radius:20px !important;
  background:rgba(255,253,247,.94) !important;
  box-shadow:0 8px 22px rgba(43,75,48,.05) !important;
}
[data-testid="stForm"],[data-testid="stExpander"],[data-testid="stTabs"],
[data-testid="stDataFrame"],[data-testid="stTable"],[data-testid="stPlotlyChart"] {
  border-radius:18px !important;
}
[data-testid="stForm"] {
  background:rgba(255,253,247,.94) !important;
  border:1px solid #E2E7DA !important;
  box-shadow:0 8px 24px rgba(43,75,48,.045) !important;
}
[data-testid="stExpander"] {
  background:rgba(255,253,247,.92) !important;border:1px solid #E2E7DA !important;
}
[data-testid="stTabs"] {
  background:rgba(255,253,247,.82) !important;
  border:1px solid #E2E7DA !important;border-radius:18px !important;
  padding:10px 14px 14px !important;
}
[data-testid="stTabs"] button[aria-selected="true"] {
  background:#E2EBD9 !important;color:#244F38 !important;font-weight:800 !important;
  border-radius:11px !important;
}
[data-testid="stTextInput"] input,[data-testid="stNumberInput"] input,
[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
[data-testid="stTextArea"] textarea {
  background:#FFFDF7 !important;border-radius:11px !important;border-color:#DDE4D7 !important;
}
.stButton>button,.stFormSubmitButton>button {
  background:#47744D !important;color:#fff !important;border:1px solid #47744D !important;
  border-radius:12px !important;font-weight:750 !important;padding:.55rem 1.05rem !important;
  box-shadow:0 4px 12px rgba(45,86,53,.12);
}
.stButton>button:hover,.stFormSubmitButton>button:hover {
  background:#244F38 !important;border-color:#244F38 !important;transform:translateY(-1px);
}
.stDownloadButton>button {
  background:#E7EEDF !important;color:#244F38 !important;border:1px solid #D6E2CE !important;
  border-radius:12px !important;font-weight:750 !important;
}
h1,h2,h3 {color:#244F38 !important;}
[data-testid="stCaptionContainer"] p {color:#748075 !important;}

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
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as PDFImage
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
    brand_cells = []
    if ICON_PATH.exists():
        brand_cells.append(PDFImage(str(ICON_PATH), width=19*mm, height=19*mm))
    brand_cells.append(Paragraph("Obesity Intelligence", styles["OIHeading"]))
    brand_table = Table([brand_cells], colWidths=([22*mm, 138*mm] if len(brand_cells) == 2 else [160*mm]))
    brand_table.setStyle(TableStyle([("VALIGN", (0,0), (-1,-1), "MIDDLE"), ("LEFTPADDING", (0,0), (-1,-1), 0), ("RIGHTPADDING", (0,0), (-1,-1), 6), ("BOTTOMPADDING", (0,0), (-1,-1), 2)]))
    story = [brand_table,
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
    mark_uri = image_data_uri(MARK_PATH) if MARK_PATH.exists() else ""
    if mark_uri:
        st.markdown(
            f'<div style="text-align:center;padding:12px 0 8px;"><img src="{mark_uri}" '
            'style="width:132px;height:132px;object-fit:contain;border-radius:22px;'
            'background:#FAF8F0;padding:7px;box-shadow:0 8px 24px rgba(0,0,0,.12);"></div>',
            unsafe_allow_html=True
        )
    st.markdown("""
      <div class="oi-name">Obesity Intelligence</div>
      <div class="oi-sub">Anthropometric & Nutrition Platform</div>
    """, unsafe_allow_html=True)
    st.divider()
    page = st.radio("NAVIGASI UTAMA", PAGES)
    st.divider()
    st.caption("PROTOTIPE • TEKNOLOGI KEDOKTERAN")


# -------------------- DASHBOARD --------------------
if page == "Dashboard":
    # Hero layout inspired by the approved reference: decorative brand panel + welcome panel.
    hero_left, hero_right = st.columns([1.0, 1.75], vertical_alignment="center", gap="large")
    with hero_left:
        logo_uri = image_data_uri(LOGO_PATH) if LOGO_PATH.exists() else ""
        if logo_uri:
            st.markdown(
                f'<div class="oi-brand-panel"><img src="{logo_uri}" alt="Obesity Intelligence"></div>',
                unsafe_allow_html=True
            )
    with hero_right:
        st.markdown("""
        <div class="oi-welcome">
          <div class="oi-eyebrow">AI-BASED OBESITY ASSESSMENT & NUTRITION MANAGEMENT</div>
          <h1>Kenali Tubuhmu.<br><span style="color:#6E8A68">Pahami Nutrisimu.</span></h1>
          <p>Selamat datang di Obesity Intelligence, platform edukasi untuk memahami klasifikasi obesitas,
          status antropometri, kebutuhan energi, dan nutrisi melalui pengalaman yang terintegrasi.</p>
          <div style="margin-top:20px;display:flex;gap:9px;flex-wrap:wrap;">
            <span style="background:#E4EBDD;color:#315B3C;padding:7px 12px;border-radius:30px;font-size:11px;font-weight:700;">✦ Machine Learning</span>
            <span style="background:#F1EBDD;color:#806B43;padding:7px 12px;border-radius:30px;font-size:11px;font-weight:700;">◎ Antropometri</span>
            <span style="background:#E8EEDF;color:#315B3C;padding:7px 12px;border-radius:30px;font-size:11px;font-weight:700;">♧ Nutrition Insight</span>
          </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
    st.markdown('<div class="oi-section">Ringkasan Aplikasi</div>', unsafe_allow_html=True)
    st.caption("Gambaran singkat sistem dan aktivitas analisis pada sesi ini.")
    m1, m2, m3 = st.columns(3, gap="medium")
    with m1:
        st.metric("Algoritma", "Random Forest", help="Algoritma klasifikasi yang digunakan pada artefak model.")
    with m2:
        st.metric("Akurasi pengujian", f"{safe_float(metrics.get('accuracy'))*100:.2f}%",
                  help="Nilai yang dibaca dari artefak model.")
    with m3:
        st.metric("Analisis sesi ini", len(st.session_state.history),
                  help="Jumlah analisis yang tersimpan sementara selama sesi aktif.")

    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
    st.markdown('<div class="oi-section">Jelajahi Fitur</div>', unsafe_allow_html=True)
    st.caption("Semua kebutuhan analisis dan edukasi tersedia dalam satu ruang kerja.")
    feature_cols = st.columns(4, gap="medium")
    feature_cards = [
        ("▥", "Prediksi Obesitas", "Klasifikasi tingkat obesitas menggunakan model Random Forest.", "#E4EEDD", "#D6E4CE"),
        ("◎", "Analisis Antropometri", "Interpretasi IMT dan pemahaman status antropometri.", "#F2EBDD", "#EDE0C9"),
        ("✚", "Kebutuhan Nutrisi", "Estimasi energi, TDEE, dan simulasi kebutuhan protein.", "#E7EEF0", "#D6E4E7"),
        ("❋", "Edukasi Kesehatan", "Materi obesitas, nutrisi, aktivitas, dan machine learning.", "#F0E8E5", "#EBDAD3"),
    ]
    for col, (icon, title, description, icon_bg, accent) in zip(feature_cols, feature_cards):
        with col:
            st.markdown(f"""
            <div class="oi-feature" style="--feature-icon-bg:{icon_bg};--feature-accent:{accent};">
              <div class="oi-feature-icon">{icon}</div>
              <div class="oi-feature-title">{title}</div>
              <div class="oi-feature-desc">{description}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
    st.markdown("""
    <div class="oi-insight-band">
      <div class="oi-insight-title">Dari data menjadi pemahaman kesehatan</div>
      <div class="oi-insight-copy">Gunakan hasil klasifikasi sebagai titik awal untuk memahami status antropometri,
      kemudian pelajari kebutuhan energi dan nutrisi secara lebih menyeluruh.</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
    st.markdown('<div class="oi-section">Alur Penggunaan</div>', unsafe_allow_html=True)
    steps = st.columns(3, gap="medium")
    step_data = [
        ("01", "Masukkan data", "Lengkapi parameter antropometri."),
        ("02", "Lihat hasil", "Pelajari hasil klasifikasi dan IMT."),
        ("03", "Pahami rekomendasi", "Eksplorasi edukasi dan kebutuhan nutrisi."),
    ]
    for col, (num, title, desc) in zip(steps, step_data):
        with col:
            st.markdown(f"""
            <div class="oi-step">
              <div class="oi-step-num">LANGKAH {num}</div>
              <div class="oi-step-title">{title}</div>
              <div class="oi-step-desc">{desc}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    st.caption("Catatan: aplikasi ini merupakan prototipe edukasi. Hasil klasifikasi bukan diagnosis dan estimasi nutrisi bukan pengganti konsultasi tenaga kesehatan.")


# -------------------- CLASSIFICATION --------------------
elif page == "Klasifikasi Obesitas":
    st.markdown("""<div class="oi-page-intro"><p><strong>Klasifikasi Obesitas</strong><br>Masukkan data antropometri untuk melihat keluaran klasifikasi model dan interpretasi IMT secara terpisah.</p></div>""", unsafe_allow_html=True)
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
    st.markdown("""<div class="oi-page-intro"><p><strong>Rekomendasi Personal</strong><br>Panduan edukatif berdasarkan hasil analisis dan kategori IMT, dengan tetap memperhatikan keterbatasan interpretasi IMT.</p></div>""", unsafe_allow_html=True)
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
    st.markdown("""<div class="oi-page-intro"><p><strong>TDEE & Nutrisi</strong><br>Eksplorasi estimasi kebutuhan energi, protein, dan kandungan gizi makanan.</p></div>""", unsafe_allow_html=True)
    st.markdown('<div class="oi-section">TDEE & nutrisi</div>', unsafe_allow_html=True)
    st.write("Hitung estimasi kebutuhan energi harian dan jelajahi simulasi asupan protein serta kandungan makanan.")
    profile = st.session_state.profile
    defaults_n = profile or {"age":21,"gender":"Male","height_cm":170.0,"weight_kg":70.0}

    with st.form("nutrition_form"):
        st.markdown("#### Data untuk perhitungan")
        c1, c2 = st.columns(2)
        with c1:
            n_age = st.number_input("Usia (tahun)", 18, 100, int(defaults_n["age"]), key="n_age")
            n_gender = st.selectbox("Jenis kelamin", ["Male","Female"],
                index=0 if defaults_n["gender"]=="Male" else 1,
                format_func=lambda x:"Laki-laki" if x=="Male" else "Perempuan", key="n_gender")
            n_height = st.number_input("Tinggi badan (cm)", 100.0, 230.0, float(defaults_n["height_cm"]), .5, key="n_height")
        with c2:
            n_weight = st.number_input("Berat badan (kg)", 25.0, 250.0, float(defaults_n["weight_kg"]), .5, key="n_weight")
            activity = {
                "Sedentari (minim aktivitas)":1.2,
                "Ringan (olahraga 1–3 hari/minggu)":1.375,
                "Sedang (olahraga 3–5 hari/minggu)":1.55,
                "Tinggi (olahraga 6–7 hari/minggu)":1.725,
                "Sangat tinggi (aktivitas berat)":1.9,
            }
            activity_label = st.selectbox("Tingkat aktivitas", list(activity.keys()))
        calc = st.form_submit_button("Hitung kebutuhan energi & protein", use_container_width=True)

    if calc:
        bmr = calculate_bmr(n_age, n_gender, n_height, n_weight)
        tdee = bmr * activity[activity_label]
        n = {
            "BMR":round(bmr), "TDEE":round(tdee),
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
        st.session_state.food_log = []

    if st.session_state.nutrition_result:
        n = st.session_state.nutrition_result
        tdee_value = float(n["TDEE"])
        st.divider()
        st.markdown("### Ringkasan kebutuhan energi")
        m1, m2 = st.columns(2)
        with m1:
            st.markdown(f"""
            <div style="background:#E9EFE7;border:1px solid #DCE6DA;border-radius:17px;padding:18px 20px;">
                <div style="font-size:12px;letter-spacing:1px;font-weight:700;color:#58745D;">BMR · ENERGI SAAT ISTIRAHAT</div>
                <div style="font-size:31px;font-weight:750;color:#35483A;margin-top:5px;">{n["BMR"]:,}</div>
                <div style="font-size:13px;color:#68766A;">kkal per hari</div>
                <div style="font-size:12px;color:#68766A;margin-top:8px;">Energi untuk mempertahankan fungsi dasar tubuh saat istirahat.</div>
            </div>""", unsafe_allow_html=True)
        with m2:
            st.markdown(f"""
            <div style="background:#F1EDE1;border:1px solid #E9E1CF;border-radius:17px;padding:18px 20px;">
                <div style="font-size:12px;letter-spacing:1px;font-weight:700;color:#88764E;">TDEE · TOTAL ENERGI HARIAN</div>
                <div style="font-size:31px;font-weight:750;color:#35483A;margin-top:5px;">{n["TDEE"]:,}</div>
                <div style="font-size:13px;color:#68766A;">kkal per hari</div>
                <div style="font-size:12px;color:#68766A;margin-top:8px;">Estimasi energi harian setelah memperhitungkan tingkat aktivitas.</div>
            </div>""", unsafe_allow_html=True)
        st.caption(f"Faktor aktivitas yang dipilih: {n['Aktivitas']}. Nilai BMR dan TDEE merupakan estimasi, bukan pengukuran langsung.")

        st.markdown("### Simulasi keseimbangan energi")
        st.write("Perubahan berikut dibandingkan dengan estimasi TDEE. Angka defisit dan surplus menggunakan titik tengah simulasi ±350–500 kkal.")
        energy_cards = [
            ("Defisit", "−425 kkal", tdee_value-425, "Asupan simulasi lebih rendah dari TDEE.", "#E8EEE5", "#55765C"),
            ("Maintenance", "0 kkal", tdee_value, "Asupan simulasi mendekati TDEE.", "#EEF0E8", "#667B69"),
            ("Surplus", "+425 kkal", tdee_value+425, "Asupan simulasi lebih tinggi dari TDEE.", "#F2EBDD", "#92774A"),
        ]
        cols = st.columns(3)
        for col, (label, delta, amount, desc, bg, fg) in zip(cols, energy_cards):
            with col:
                st.markdown(f"""
                <div style="background:{bg};border:1px solid {fg}33;border-radius:16px;padding:16px 15px;min-height:150px;">
                    <div style="font-size:13px;font-weight:700;color:{fg};">{label.upper()}</div>
                    <div style="font-size:25px;font-weight:750;color:#354139;margin:9px 0 2px;">{delta}</div>
                    <div style="font-size:14px;font-weight:650;color:#4E5B50;">{round(amount):,} kkal/hari</div>
                    <div style="font-size:11px;line-height:1.45;color:#69756B;margin-top:8px;">{desc}</div>
                </div>""", unsafe_allow_html=True)

        energy_df = pd.DataFrame([
            ["Defisit", round(tdee_value-500), round(tdee_value-350)],
            ["Maintenance", round(tdee_value), round(tdee_value)],
            ["Surplus", round(tdee_value+350), round(tdee_value+500)],
        ], columns=["Strategi", "Batas bawah (kkal)", "Batas atas (kkal)"])
        st.markdown("#### Rentang estimasi energi")
        st.dataframe(energy_df, hide_index=True, use_container_width=True)
        st.caption("Simulasi defisit/surplus bukan resep diet individual. Kebutuhan aktual dipengaruhi kondisi kesehatan, komposisi tubuh, dan perubahan aktivitas.")

        st.markdown("### Simulasi target protein")
        st.write("Pilih skenario untuk memahami bagaimana angka gram protein berubah menurut berat badan. Angka ini bukan kategori kebutuhan universal.")
        protein_values = [
            ("1,2 g/kg", float(n["Protein 1,2 g/kg"].split()[0]), "Skenario lebih rendah"),
            ("1,5 g/kg", float(n["Protein 1,5 g/kg"].split()[0]), "Skenario menengah"),
            ("2,0 g/kg", float(n["Protein 2,0 g/kg"].split()[0]), "Skenario lebih tinggi"),
        ]
        pcols = st.columns(3)
        for col, (label, val, note) in zip(pcols, protein_values):
            with col:
                st.markdown(f"""
                <div style="background:#F5F5EF;border:1px solid #E5E6DC;border-radius:16px;padding:17px;text-align:center;">
                    <div style="font-size:13px;font-weight:700;color:#667C69;">{label}</div>
                    <div style="font-size:27px;font-weight:750;color:#354139;margin:8px 0 2px;">{val:.1f}</div>
                    <div style="font-size:12px;color:#68766A;">gram per hari</div>
                    <div style="font-size:11px;color:#8A8E83;margin-top:7px;">{note}</div>
                </div>""", unsafe_allow_html=True)
        st.caption("Perhitungan di atas menggunakan berat badan aktual sebagai simulasi. Pada individu dengan obesitas, pendekatan ini dapat menghasilkan estimasi terlalu tinggi. Berat badan ideal/adjusted, tujuan aktivitas, dan kondisi klinis perlu dipertimbangkan bersama dokter atau ahli gizi.")
        with st.expander("Bagaimana memahami angka protein ini?"):
            st.markdown("""
            - **Protein** membantu pemeliharaan dan perbaikan jaringan, massa otot, serta pembentukan enzim dan hormon.
            - **Asupan kurang dalam jangka panjang** dapat mengganggu pemeliharaan massa otot, perbaikan jaringan, dan pemulihan.
            - **Asupan memadai** membantu memenuhi kebutuhan tubuh, tetapi jumlah yang tepat berbeda menurut usia, aktivitas, kondisi kesehatan, dan tujuan individu.
            - **Asupan berlebihan** tidak otomatis membentuk otot lebih banyak, dapat menambah total kalori, dan berisiko tidak sesuai bagi sebagian orang dengan penyakit ginjal.
            """)
        st.markdown("#### Sumber protein sehari-hari")
        st.write("Sumber hewani: telur, ikan, ayam, daging sapi, dan susu. Sumber nabati: tempe, tahu, kacang-kacangan, dan lentil. Kandungan protein berbeda menurut bahan, porsi, dan cara pengolahan.")

        st.markdown("### Food Nutrition Calculator")
        st.write("Susun daftar makanan harian dan lihat estimasi energi serta makronutrien berdasarkan berat makanan yang dimasukkan.")

        st.info("Nilai nutrisi merupakan estimasi per 100 gram bagian yang dapat dimakan. Hasil dapat berubah menurut varietas, merek, potongan, kadar air, resep, dan metode memasak. Untuk makanan goreng atau berbumbu, minyak dan bahan tambahan perlu dihitung terpisah.")

        food_data = {
            "Protein hewani": {
                "Telur ayam rebus": {"kcal":155, "protein":12.6, "carbs":1.1, "fat":10.6},
                "Dada ayam rebus tanpa kulit": {"kcal":165, "protein":31.0, "carbs":0.0, "fat":3.6},
                "Ikan kembung kukus/panggang": {"kcal":190, "protein":20.0, "carbs":0.0, "fat":11.5},
                "Daging sapi tanpa lemak panggang": {"kcal":217, "protein":26.1, "carbs":0.0, "fat":12.0},
                "Ikan tuna matang": {"kcal":132, "protein":29.0, "carbs":0.0, "fat":0.6},
            },
            "Protein nabati": {
                "Tempe kukus": {"kcal":193, "protein":20.3, "carbs":7.6, "fat":10.8},
                "Tahu putih rebus": {"kcal":76, "protein":8.1, "carbs":1.9, "fat":4.8},
                "Kacang merah rebus": {"kcal":127, "protein":8.7, "carbs":22.8, "fat":0.5},
                "Edamame rebus": {"kcal":121, "protein":12.0, "carbs":8.9, "fat":5.2},
            },
            "Karbohidrat": {
                "Nasi putih (dimasak)": {"kcal":130, "protein":2.7, "carbs":28.2, "fat":0.3},
                "Kentang rebus": {"kcal":87, "protein":1.9, "carbs":20.1, "fat":0.1},
                "Ubi jalar kukus": {"kcal":90, "protein":2.0, "carbs":20.7, "fat":0.2},
                "Oatmeal (kering)": {"kcal":389, "protein":16.9, "carbs":66.3, "fat":6.9},
                "Roti tawar": {"kcal":266, "protein":8.9, "carbs":49.4, "fat":3.2},
            },
            "Buah dan sayur": {
                "Pisang segar": {"kcal":89, "protein":1.1, "carbs":22.8, "fat":0.3},
                "Apel segar": {"kcal":52, "protein":0.3, "carbs":13.8, "fat":0.2},
                "Pepaya segar": {"kcal":43, "protein":0.5, "carbs":10.8, "fat":0.3},
                "Brokoli rebus": {"kcal":35, "protein":2.4, "carbs":7.2, "fat":0.4},
                "Bayam rebus": {"kcal":23, "protein":3.0, "carbs":3.8, "fat":0.3},
            },
            "Susu dan olahan": {
                "Susu sapi cair": {"kcal":61, "protein":3.2, "carbs":4.8, "fat":3.3},
                "Yoghurt plain": {"kcal":61, "protein":3.5, "carbs":4.7, "fat":3.3},
                "Keju cheddar": {"kcal":403, "protein":24.9, "carbs":1.3, "fat":33.1},
            },
        }

        if "food_log" not in st.session_state:
            st.session_state.food_log = []

        goal = st.selectbox(
            "Tujuan pemantauan (opsional)",
            ["Tidak memilih tujuan", "Weight Loss", "Maintenance", "Bulking"],
            help="Pilihan ini membantu memberi konteks edukasi, bukan menentukan target kalori atau diagnosis secara otomatis."
        )
        if goal != "Tidak memilih tujuan":
            goal_notes = {
                "Weight Loss": "Fokus umum: pola makan seimbang dan pengaturan asupan energi secara bertahap. Hindari pembatasan ekstrem.",
                "Maintenance": "Fokus umum: menjaga pola makan dan aktivitas yang mendukung kestabilan berat badan.",
                "Bulking": "Fokus umum: latihan kekuatan progresif, asupan energi yang sesuai, protein cukup, dan pemulihan. Tidak cukup hanya menambah protein."
            }
            st.caption(goal_notes[goal])

        # Selectbox kategori dan makanan sengaja berada di luar form agar Streamlit
        # langsung melakukan rerun saat kategori berubah dan memperbarui pilihan makanan.
        f1, f2 = st.columns([1, 2])
        with f1:
            food_category = st.selectbox(
                "Kategori makanan",
                list(food_data.keys()),
                key="food_category_select",
            )

        food_options = list(food_data[food_category].keys())
        # Reset pilihan makanan jika pilihan sebelumnya tidak termasuk kategori baru.
        if st.session_state.get("food_item_select") not in food_options:
            st.session_state["food_item_select"] = food_options[0]

        with f2:
            food_name = st.selectbox(
                "Pilih makanan dan metode pengolahan",
                food_options,
                key="food_item_select",
            )

        f3, f4 = st.columns([1, 1])
        with f3:
            portion = st.number_input(
                "Berat porsi (gram)",
                min_value=1,
                max_value=2000,
                value=100,
                step=10,
                key="food_portion_input",
            )
        with f4:
            meal_name = st.selectbox(
                "Waktu makan",
                ["Sarapan", "Makan siang", "Makan malam", "Camilan"],
                key="food_meal_select",
            )
        add_food = st.button(
            "Tambahkan ke daftar makanan",
            use_container_width=True,
            key="add_food_item",
        )

        if add_food:
            item = food_data[food_category][food_name]
            factor = portion / 100
            st.session_state.food_log.append({
                "Waktu makan": meal_name,
                "Makanan": food_name,
                "Porsi": f"{portion} g",
                "Energi (kkal)": round(item["kcal"] * factor),
                "Protein (g)": round(item["protein"] * factor, 1),
                "Karbohidrat (g)": round(item["carbs"] * factor, 1),
                "Lemak (g)": round(item["fat"] * factor, 1),
            })

        if st.session_state.food_log:
            food_df = pd.DataFrame(st.session_state.food_log)
            st.markdown("#### Daftar makanan")
            st.dataframe(food_df, hide_index=True, use_container_width=True)
            total_kcal = int(food_df["Energi (kkal)"].sum())
            total_protein = float(food_df["Protein (g)"].sum())
            total_carbs = float(food_df["Karbohidrat (g)"].sum())
            total_fat = float(food_df["Lemak (g)"].sum())

            st.markdown("#### Ringkasan total asupan dari daftar")
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Energi", f"{total_kcal:,} kkal")
            k2.metric("Protein", f"{total_protein:.1f} g")
            k3.metric("Karbohidrat", f"{total_carbs:.1f} g")
            k4.metric("Lemak", f"{total_fat:.1f} g")

            macro_fig = go.Figure(data=[go.Pie(
                labels=["Protein", "Karbohidrat", "Lemak"],
                values=[total_protein * 4, total_carbs * 4, total_fat * 9],
                hole=0.62,
                textinfo="label+percent",
                marker=dict(colors=["#718875", "#C7B58A", "#C98F78"]),
            )])
            macro_fig.update_layout(
                height=320,
                margin=dict(l=10, r=10, t=25, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                showlegend=False,
                annotations=[dict(text="Komposisi<br>energi", x=0.5, y=0.5, showarrow=False,
                                  font=dict(size=13, color="#465348"))],
            )
            st.plotly_chart(macro_fig, use_container_width=True)

            if st.button("Kosongkan daftar makanan"):
                st.session_state.food_log = []
                st.rerun()
        else:
            st.info("Belum ada makanan yang ditambahkan. Pilih kategori, makanan, waktu makan, dan berat porsi untuk mulai menghitung.")

        st.caption("Simulator ini menghitung total dari makanan yang dimasukkan, bukan menilai kecukupan gizi harian secara otomatis. Metode menggoreng, minyak, saus, gula, dan bumbu tambahan belum dihitung sebagai komponen terpisah.")
        st.warning("Mifflin–St Jeor dan faktor aktivitas hanya menghasilkan estimasi. Simulasi defisit/surplus dan simulator makanan bukan resep diet individual. Halaman ini tidak ditujukan untuk anak, kehamilan, menyusui, atau kondisi medis tertentu.")
        if st.session_state.latest_result:
            pdf = make_pdf(st.session_state.latest_result, st.session_state.latest_probabilities, n)
            if pdf:
                st.download_button("Unduh laporan PDF (klasifikasi + nutrisi)", pdf, "laporan_obesity_nutrition.pdf", "application/pdf")

# -------------------- HISTORY --------------------
elif page == "Riwayat Analisis":
    st.markdown("""<div class="oi-page-intro"><p><strong>Riwayat Analisis</strong><br>Tinjau hasil analisis yang tersimpan sementara selama sesi aplikasi aktif.</p></div>""", unsafe_allow_html=True)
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
    st.markdown("""<div class="oi-page-intro"><p><strong>Edukasi Kesehatan</strong><br>Pelajari konsep obesitas, IMT, energi, protein, aktivitas fisik, dan machine learning.</p></div>""", unsafe_allow_html=True)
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
    st.markdown("""<div class="oi-page-intro"><p><strong>Informasi Model</strong><br>Tinjau algoritma, data, metrik evaluasi, dan batasan penggunaan model.</p></div>""", unsafe_allow_html=True)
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

st.divider()
st.caption("Obesity Intelligence • Prototipe project akhir Teknologi Kedokteran • Sage & Cream Edition")
