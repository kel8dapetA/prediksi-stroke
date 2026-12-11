# =====================================================================
#  StrokeCare Analytics
#  Aplikasi Streamlit untuk Final Project Data Mining dan Visualisasi
#  Prediksi Risiko Stroke (Stroke Prediction Dataset, Kaggle)
# =====================================================================
import os
from datetime import date

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------
# 1. Pengaturan halaman dan palet warna
# ---------------------------------------------------------------------
st.set_page_config(page_title="StrokeCare Analytics", page_icon="🩺", layout="wide",
                   initial_sidebar_state="expanded")

BLACK_PINE = "#152026"
DEEP_OCEAN = "#1B3D59"
WINDSTORM = "#6A97C0"
MELTING_ICE = "#B3D5F1"
AVALANCHE = "#D4EEF8"
SUN_BEAM = "#F3EED8"
LATAR = "#F2F8FB"     # latar halaman (Avalanche yang sangat muda)
ABU = "#5B6B78"       # teks keterangan

KATEGORI = ["hypertension", "heart_disease", "ever_married", "work_type", "smoking_status"]
ANGKA = ["age", "avg_glucose_level", "bmi"]

NAMA = {
    "age": "Umur", "avg_glucose_level": "Kadar gula darah", "bmi": "BMI",
    "hypertension": "Hipertensi", "heart_disease": "Penyakit jantung", "ever_married": "Pernah menikah",
    "work_type": "Jenis pekerjaan", "smoking_status": "Status merokok", "gender": "Jenis kelamin",
    "Residence_type": "Tempat tinggal", "stroke": "Stroke",
}
SATUAN = {"age": "tahun", "avg_glucose_level": "mg/dL", "bmi": "kg/m²"}
ISI = {
    "hypertension": {0: "Tidak", 1: "Ya"},
    "heart_disease": {0: "Tidak", 1: "Ya"},
    "ever_married": {"No": "Tidak", "Yes": "Ya"},
    "work_type": {"Private": "Pegawai swasta", "Self-employed": "Wiraswasta", "Govt_job": "Pegawai negeri",
                  "Not_working": "Anak-anak / belum bekerja"},
    "smoking_status": {"never smoked": "Tidak pernah merokok", "formerly smoked": "Pernah merokok",
                       "smokes": "Masih merokok", "Unknown": "Tidak diketahui"},
    "gender": {"Male": "Laki-laki", "Female": "Perempuan"},
    "Residence_type": {"Urban": "Kota", "Rural": "Desa"},
}


def angka_id(x, des=0):
    """Format angka gaya Indonesia: 5.109 dan 4,9."""
    teks = f"{x:,.{des}f}"
    return teks.replace(",", "#").replace(".", ",").replace("#", ".")


# ---------------------------------------------------------------------
# 2. Tampilan global (CSS untuk elemen bawaan Streamlit)
# ---------------------------------------------------------------------
IKON_MENU = {
    1: '<path d="M3 11l9-8 9 8v10a1 1 0 0 1-1 1h-5v-7H9v7H4a1 1 0 0 1-1-1z"/>',
    2: '<path d="M3 3v18h18"/><path d="M7 15l4-4 3 3 5-6"/>',
    3: '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1.5"/>',
    4: '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
    5: '<circle cx="12" cy="12" r="9"/><path d="M12 16v-5M12 8h.01"/>',
}


def ikon_css(n, warna):
    svg = (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='{warna}' "
           f"stroke-width='2' stroke-linecap='round' stroke-linejoin='round'>{IKON_MENU[n]}</svg>")
    return "url(\"data:image/svg+xml;utf8," + svg.replace("#", "%23").replace('"', "'") + "\")"


ikon_menu_css = "".join(
    f'section[data-testid="stSidebar"] div[role="radiogroup"] > label:nth-child({n})::before'
    f'{{background-image:{ikon_css(n, WINDSTORM)};}}'
    f'section[data-testid="stSidebar"] div[role="radiogroup"] > label:nth-child({n}):has(input:checked)::before'
    f'{{background-image:{ikon_css(n, "#FFFFFF")};}}'
    for n in IKON_MENU)

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@500;600;700;800&family=Rubik:wght@400;500;600&display=swap');

html, body, .stApp, .stMarkdown, .stText, p, label, input, textarea, button,
[data-testid="stWidgetLabel"], [data-baseweb="select"] div, .stDataFrame {{
    font-family: 'Rubik', sans-serif !important;
}}
h1, h2, h3, h4 {{ font-family: 'Manrope', sans-serif !important; color: {BLACK_PINE}; }}
.stApp {{ background: {LATAR}; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1420px; }}

/* ----- Sidebar ala Rhythm Admin ----- */
section[data-testid="stSidebar"] {{ background: #FFFFFF; border-right: 1px solid #E4EEF4; }}
section[data-testid="stSidebar"] .block-container {{ padding-top: 1rem; }}
section[data-testid="stSidebar"] div[role="radiogroup"] {{ gap: 6px; }}
section[data-testid="stSidebar"] div[role="radiogroup"] > label {{
    display: flex; align-items: center; gap: 12px; width: 100%;
    padding: 11px 14px; border-radius: 14px; margin: 0; cursor: pointer;
    transition: all .25s ease;
}}
section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-of-type {{ display: none; }}
section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:has([data-testid="stMarkdownContainer"]) {{ display: block !important; }}
section[data-testid="stSidebar"] div[role="radiogroup"] > label::before {{
    content: ""; width: 20px; height: 20px; flex: 0 0 20px; background-size: contain; background-repeat: no-repeat;
}}
section[data-testid="stSidebar"] div[role="radiogroup"] > label p {{
    font-size: 15px; color: {ABU}; font-weight: 500;
}}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {{ background: {AVALANCHE}; }}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {{
    background: {DEEP_OCEAN}; box-shadow: 0 8px 18px rgba(27,61,89,.25);
}}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {{ color: #FFFFFF; }}
{ikon_menu_css}

/* ----- Kartu putih (container dengan key berawalan "kartu") ----- */
div[class*="st-key-kartu"] {{
    background: #FFFFFF; border: 1px solid #E4EEF4; border-radius: 24px;
    padding: 20px 22px 14px 22px; box-shadow: 0 10px 30px rgba(27,61,89,.06);
    animation: muncul .7s ease both;
}}
@keyframes muncul {{ from {{ opacity: 0; transform: translateY(14px); }} to {{ opacity: 1; transform: none; }} }}

/* ----- Input ----- */
div[data-baseweb="select"] > div, div[data-baseweb="input"] > div, .stNumberInput input {{
    border-radius: 12px !important; background: #F4F9FC !important;
}}
.stButton > button, .stFormSubmitButton > button {{
    background: {DEEP_OCEAN}; color: #FFFFFF; border: none; border-radius: 14px;
    padding: 10px 26px; font-weight: 600; transition: transform .2s ease, box-shadow .2s ease;
}}
.stButton > button:hover, .stFormSubmitButton > button:hover {{
    color: #FFFFFF; background: {BLACK_PINE}; transform: translateY(-2px);
    box-shadow: 0 10px 20px rgba(27,61,89,.25);
}}
.judul-kartu {{ font-family: 'Manrope', sans-serif; font-weight: 700; font-size: 19px; color: {BLACK_PINE}; margin: 2px 0 0 0; }}
.sub-kartu {{ font-size: 13.5px; color: {ABU}; margin: 2px 0 6px 0; }}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------
# 3. Komponen visual (HTML + CSS + sedikit JavaScript, tanpa library luar)
# ---------------------------------------------------------------------
GAYA_KOMPONEN = f"""
<link href="https://fonts.googleapis.com/css2?family=Manrope:wght@500;600;700;800&family=Rubik:wght@400;500;600&display=swap" rel="stylesheet">
<style>
* {{ box-sizing: border-box; }}
body {{ margin: 0; padding: 4px 6px 10px 6px; background: transparent; font-family: 'Rubik', sans-serif; color: {BLACK_PINE}; }}
.mn {{ font-family: 'Manrope', sans-serif; }}
.kartu {{ background: #FFFFFF; border: 1px solid #E4EEF4; border-radius: 24px; padding: 18px 20px;
          box-shadow: 0 10px 30px rgba(27,61,89,.06); animation: naik .7s cubic-bezier(.2,.8,.2,1) both; }}
.judul {{ font-family: 'Manrope', sans-serif; font-weight: 700; font-size: 18px; margin: 0; }}
.sub {{ font-size: 13px; color: {ABU}; margin: 3px 0 0 0; }}
.chip {{ display: inline-flex; align-items: center; gap: 7px; padding: 7px 14px; border-radius: 999px;
         font-size: 13px; font-weight: 500; }}
@keyframes naik {{ from {{ opacity: 0; transform: translateY(16px); }} to {{ opacity: 1; transform: none; }} }}
@keyframes tumbuhY {{ from {{ transform: scaleY(0); }} to {{ transform: scaleY(1); }} }}
@keyframes tumbuhX {{ from {{ transform: scaleX(0); }} to {{ transform: scaleX(1); }} }}
@keyframes pudar {{ from {{ opacity: 0; }} to {{ opacity: 1; }} }}
@keyframes denyut {{ 0%,100% {{ transform: scale(1); }} 15% {{ transform: scale(1.12); }} 30% {{ transform: scale(1); }} 45% {{ transform: scale(1.08); }} }}
@keyframes ekg {{ from {{ stroke-dashoffset: 1000; }} to {{ stroke-dashoffset: 0; }} }}
@keyframes geser {{ 0% {{ background-position: 0% 50%; }} 50% {{ background-position: 100% 50%; }} 100% {{ background-position: 0% 50%; }} }}
@keyframes melayang {{ 0%,100% {{ transform: translateY(0); }} 50% {{ transform: translateY(-8px); }} }}
@keyframes isi {{ from {{ stroke-dashoffset: var(--panjang); }} }}
</style>
"""

HITUNG_JS = """
<script>
document.querySelectorAll('[data-hitung]').forEach(function (el) {
  var akhir = parseFloat(el.dataset.hitung), des = parseInt(el.dataset.des || '0'),
      depan = el.dataset.depan || '', belakang = el.dataset.belakang || '', mulai = null, lama = 1300;
  function fmt(x) {
    var s = x.toFixed(des).split('.');
    s[0] = s[0].replace(/\\B(?=(\\d{3})+(?!\\d))/g, '.');
    return s.join(',');
  }
  function langkah(t) {
    if (!mulai) mulai = t;
    var p = Math.min((t - mulai) / lama, 1), e = 1 - Math.pow(1 - p, 3);
    el.textContent = depan + fmt(akhir * e) + belakang;
    if (p < 1) requestAnimationFrame(langkah);
  }
  requestAnimationFrame(langkah);
});
</script>
"""


def tampilkan(isi_html, tinggi):
    components.html(f"<html><head>{GAYA_KOMPONEN}</head><body>{isi_html}{HITUNG_JS}</body></html>",
                    height=tinggi)


IKON = {
    "users": '<path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M23 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/>',
    "heart": '<path d="M20.8 4.6a5.5 5.5 0 0 0-7.8 0L12 5.7l-1-1.1a5.5 5.5 0 0 0-7.8 7.8l1 1.1L12 21.2l7.8-7.7 1-1.1a5.5 5.5 0 0 0 0-7.8z"/>',
    "activity": '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
    "percent": '<line x1="19" y1="5" x2="5" y2="19"/><circle cx="6.5" cy="6.5" r="2.5"/><circle cx="17.5" cy="17.5" r="2.5"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "drop": '<path d="M12 2.7l5.7 5.6a8 8 0 1 1-11.4 0z"/>',
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="M9 12l2 2 4-4"/>',
    "calendar": '<rect x="3" y="4" width="18" height="18" rx="3"/><path d="M16 2v4M8 2v4M3 10h18"/>',
    "bell": '<path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9"/><path d="M13.7 21a2 2 0 0 1-3.4 0"/>',
    "user": '<path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/>',
    "cross": '<path d="M9 3h6v6h6v6h-6v6H9v-6H3V9h6z"/>',
    "search": '<circle cx="11" cy="11" r="7"/><path d="M21 21l-4.3-4.3"/>',
    "alert": '<path d="M10.3 3.9L1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/><path d="M12 9v4M12 17h.01"/>',
    "check": '<path d="M20 6L9 17l-5-5"/>',
    "layers": '<path d="M12 2l10 5-10 5L2 7z"/><path d="M2 17l10 5 10-5M2 12l10 5 10-5"/>',
}


def ikon(nama, warna="#FFFFFF", ukuran=22, tebal=2):
    return (f'<svg width="{ukuran}" height="{ukuran}" viewBox="0 0 24 24" fill="none" stroke="{warna}" '
            f'stroke-width="{tebal}" stroke-linecap="round" stroke-linejoin="round">{IKON[nama]}</svg>')


def bulat_ikon(nama, latar=DEEP_OCEAN, warna="#FFFFFF", d=46, ukuran=22):
    return (f'<div style="width:{d}px;height:{d}px;border-radius:50%;background:{latar};display:flex;'
            f'align-items:center;justify-content:center;flex:0 0 {d}px">{ikon(nama, warna, ukuran)}</div>')


def grafik_kolom(label, nilai, warna, format_nilai, tinggi_plot=200, garis=None, keterangan_garis=""):
    """Grafik batang tegak. Label nilai, batang, dan label kategori punya baris masing-masing,
    jadi tulisan tidak akan pernah terpotong."""
    maks = max(max(nilai), garis or 0) * 1.12 or 1
    kolom = ""
    for i, (l, v, w) in enumerate(zip(label, nilai, warna)):
        t = v / maks * 100
        kolom += f"""
        <div style="flex:1;display:flex;flex-direction:column;align-items:center;min-width:0">
          <div style="height:{tinggi_plot}px;width:100%;display:flex;flex-direction:column;justify-content:flex-end;align-items:center">
            <div class="mn" style="font-weight:700;font-size:13px;margin-bottom:6px;white-space:nowrap;
                 animation:pudar .5s ease {0.6 + i * .08:.2f}s both">{format_nilai(v)}</div>
            <div style="width:62%;max-width:56px;height:{t:.1f}%;background:{w};border-radius:12px 12px 6px 6px;
                 transform-origin:bottom;animation:tumbuhY 1.1s cubic-bezier(.2,.8,.2,1) {i * .08:.2f}s both"></div>
          </div>
          <div style="margin-top:8px;font-size:12.5px;color:{ABU};text-align:center;line-height:1.2">{l}</div>
        </div>"""
    garis_html = ""
    if garis:
        posisi = garis / maks * tinggi_plot
        garis_html = (f'<div style="position:absolute;left:0;right:0;bottom:{posisi:.0f}px;border-top:2px dashed {WINDSTORM};'
                      f'animation:pudar .6s ease 1s both"><span style="position:absolute;left:0;top:-22px;font-size:11.5px;'
                      f'color:{WINDSTORM};background:#fff;padding:0 4px">{keterangan_garis}</span></div>')
    return f"""
    <div style="position:relative">
      <div style="position:absolute;left:0;right:0;top:0;height:{tinggi_plot}px">{garis_html}</div>
      <div style="display:flex;gap:6px;align-items:stretch">{kolom}</div>
    </div>"""


def grafik_batang(baris, maks=None, lebar_label=150, lebar_nilai=64):
    """Grafik batang mendatar. baris = list of dict(label, nilai, warna, teks, sd(opsional), sub(opsional))."""
    maks = maks or max(b["nilai"] + b.get("sd", 0) for b in baris) * 1.05
    isi = ""
    for i, b in enumerate(baris):
        p = b["nilai"] / maks * 100
        sd = ""
        if b.get("sd"):
            kiri, kanan = (b["nilai"] - b["sd"]) / maks * 100, (b["nilai"] + b["sd"]) / maks * 100
            sd = (f'<div style="position:absolute;left:{kiri:.1f}%;width:{kanan - kiri:.1f}%;top:50%;height:0;'
                  f'border-top:2px solid {BLACK_PINE};animation:pudar .4s ease {0.9 + i * .08:.2f}s both">'
                  f'<span style="position:absolute;left:0;top:-6px;height:10px;border-left:2px solid {BLACK_PINE}"></span>'
                  f'<span style="position:absolute;right:0;top:-6px;height:10px;border-left:2px solid {BLACK_PINE}"></span></div>')
        sub = f'<div style="font-size:11.5px;color:{ABU}">{b["sub"]}</div>' if b.get("sub") else ""
        isi += f"""
        <div style="display:grid;grid-template-columns:{lebar_label}px 1fr {lebar_nilai}px;align-items:center;gap:12px;margin:9px 0">
          <div style="font-size:13.5px;text-align:right;line-height:1.2">{b["label"]}{sub}</div>
          <div style="position:relative;height:22px;background:#F1F6FA;border-radius:999px">
            <div style="height:100%;width:{p:.1f}%;background:{b["warna"]};border-radius:999px;transform-origin:left;
                 animation:tumbuhX 1.1s cubic-bezier(.2,.8,.2,1) {i * .08:.2f}s both"></div>{sd}
          </div>
          <div class="mn" style="font-weight:700;font-size:14px;animation:pudar .5s ease {0.6 + i * .08:.2f}s both">{b["teks"]}</div>
        </div>"""
    return isi


def donat(bagian, tengah_atas, tengah_bawah, d=190, tebal=26):
    r = (d - tebal) / 2
    keliling = 2 * np.pi * r
    total = sum(v for _, v, _ in bagian)
    lingkar, awal = "", 0
    for i, (nama, v, w) in enumerate(bagian):
        panjang = v / total * keliling
        lingkar += (f'<circle cx="{d / 2}" cy="{d / 2}" r="{r:.1f}" fill="none" stroke="{w}" stroke-width="{tebal}" '
                    f'stroke-dasharray="{panjang:.1f} {keliling:.1f}" stroke-dashoffset="{-awal:.1f}" '
                    f'stroke-linecap="butt" transform="rotate(-90 {d / 2} {d / 2})" '
                    f'style="--panjang:{panjang:.1f};animation:pudar .3s ease {i * .5:.1f}s both"/>')
        awal += panjang
    return f"""
    <div style="position:relative;width:{d}px;height:{d}px;margin:0 auto;animation:naik .8s ease both">
      <svg width="{d}" height="{d}"><circle cx="{d / 2}" cy="{d / 2}" r="{r:.1f}" fill="none" stroke="#F1F6FA" stroke-width="{tebal}"/>{lingkar}</svg>
      <div style="position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center">
        <div class="mn" style="font-weight:800;font-size:28px">{tengah_atas}</div>
        <div style="font-size:12.5px;color:{ABU}">{tengah_bawah}</div>
      </div>
    </div>"""


def meteran(nilai, batas=None, teks_atas="", teks_bawah="", warna=DEEP_OCEAN, lebar=300):
    """Meteran setengah lingkaran (mirip Wellness Score). nilai dan batas dalam rentang 0-1."""
    r, tebal = lebar / 2 - 20, 24
    cx, cy = lebar / 2, lebar / 2
    panjang = np.pi * r
    isi = max(min(nilai, 1), 0) * panjang
    tanda = ""
    if batas is not None:
        sudut = np.pi * (1 - batas)
        x1, y1 = cx + (r - 22) * np.cos(sudut), cy - (r - 22) * np.sin(sudut)
        x2, y2 = cx + (r + 22) * np.cos(sudut), cy - (r + 22) * np.sin(sudut)
        xt, yt = cx + (r + 30) * np.cos(sudut), cy - (r + 30) * np.sin(sudut)
        tanda = (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{BLACK_PINE}" stroke-width="3" '
                 f'stroke-linecap="round" style="animation:pudar .5s ease 1.2s both"/>'
                 f'<text x="{xt:.1f}" y="{yt:.1f}" font-size="12" fill="{BLACK_PINE}" text-anchor="middle" '
                 f'font-family="Rubik, sans-serif" style="animation:pudar .5s ease 1.3s both">batas {batas * 100:.0f}%</text>')
    jalur = f"M {cx - r:.1f} {cy:.1f} A {r:.1f} {r:.1f} 0 0 1 {cx + r:.1f} {cy:.1f}"
    tinggi = lebar / 2 + 24
    busur = "" if isi <= 0 else (
        f'<path d="{jalur}" fill="none" stroke="{warna}" stroke-width="{tebal}" stroke-linecap="round" '
        f'stroke-dasharray="{isi:.1f} {panjang:.1f}" style="--panjang:{isi:.1f};stroke-dashoffset:0;'
        f'animation:isi 1.4s cubic-bezier(.2,.8,.2,1) both"/>')
    return f"""
    <div style="position:relative;width:100%;max-width:{lebar}px;margin:0 auto">
      <svg width="100%" viewBox="0 -18 {lebar} {tinggi:.0f}" style="display:block;overflow:visible">
        <path d="{jalur}" fill="none" stroke="#EAF2F7" stroke-width="{tebal}" stroke-linecap="round"/>
        {busur}
        {tanda}
      </svg>
      <div style="position:absolute;left:0;right:0;bottom:6px;text-align:center">
        <div class="mn" style="font-weight:800;font-size:40px;line-height:1">{teks_atas}</div>
        <div style="font-size:13px;color:{ABU};margin-top:4px">{teks_bawah}</div>
      </div>
    </div>"""


def kartu_kpi(daftar):
    """daftar = list of (ikon, latar_ikon, judul, angka, desimal, belakang, keterangan)."""
    isi = ""
    for i, (ik, latar, judul, nilai, des, belakang, ket) in enumerate(daftar):
        isi += f"""
        <div class="kartu" style="flex:1;min-width:0;display:flex;flex-direction:column;gap:12px;animation-delay:{i * .1:.1f}s">
          <div style="display:flex;justify-content:space-between;align-items:center">
            {bulat_ikon(ik, latar, DEEP_OCEAN if latar in (AVALANCHE, MELTING_ICE, SUN_BEAM) else "#FFFFFF")}
            <span style="font-size:12px;color:{ABU};text-align:right">{ket}</span>
          </div>
          <div style="font-size:14px;color:{ABU}">{judul}</div>
          <div class="mn" style="font-weight:800;font-size:32px;line-height:1"
               data-hitung="{nilai}" data-des="{des}" data-belakang="{belakang}">0</div>
        </div>"""
    return f'<div style="display:flex;gap:16px">{isi}</div>'


_nomor_kartu = [0]


def kartu():
    """Container putih berbentuk kartu. Setiap kartu diberi key unik agar bisa diberi gaya CSS."""
    _nomor_kartu[0] += 1
    return st.container(key=f"kartu_{_nomor_kartu[0]}")


def judul_kartu(judul, sub=""):
    st.markdown(f'<p class="judul-kartu">{judul}</p>' + (f'<p class="sub-kartu">{sub}</p>' if sub else ""),
                unsafe_allow_html=True)


def kepala_halaman(judul, sub, chip_kiri):
    """Bagian atas setiap halaman: judul, sapaan, chip tanggal, dan banner EKG beranimasi."""
    hari = date.today()
    bulan = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"][hari.month - 1]
    ekg = ("M0 60 L120 60 L135 60 L145 30 L155 90 L165 15 L178 100 L190 60 L260 60 L275 48 L290 60 "
           "L400 60 L415 60 L425 30 L435 90 L445 15 L458 100 L470 60 L540 60 L555 48 L570 60 L700 60")
    tampilkan(f"""
    <style>@media (max-width:1020px) {{ .sembunyi {{ display:none !important; }} }}</style>
    <div style="display:flex;gap:10px;justify-content:space-between;align-items:center;margin-bottom:14px;animation:naik .6s ease both">
      <div>
        <div class="mn" style="font-weight:800;font-size:34px;line-height:1.1">{judul}</div>
        <div style="font-size:14px;color:{ABU};margin-top:4px">{sub}</div>
      </div>
      <div style="display:flex;align-items:center;gap:10px">
        <span class="chip sembunyi" style="background:{SUN_BEAM};color:{DEEP_OCEAN}">{ikon("layers", DEEP_OCEAN, 16)}{chip_kiri}</span>
        <span class="chip" style="background:{DEEP_OCEAN};color:#fff">{ikon("calendar", "#fff", 16)}{hari.day} {bulan} {hari.year}</span>
        <div style="width:42px;height:42px;border-radius:50%;background:#fff;border:1px solid #E4EEF4;display:flex;
             align-items:center;justify-content:center;position:relative">{ikon("bell", DEEP_OCEAN, 19)}
             <span style="position:absolute;top:9px;right:10px;width:8px;height:8px;border-radius:50%;background:{WINDSTORM}"></span></div>
        <div style="display:flex;align-items:center;gap:9px;background:#fff;border:1px solid #E4EEF4;border-radius:999px;padding:4px 14px 4px 4px">
          {bulat_ikon("user", AVALANCHE, DEEP_OCEAN, 34, 17)}
          <div style="line-height:1.15"><div style="font-weight:600;font-size:13px">Halo, Kelompok X 👋</div>
          <div style="font-size:11px;color:{ABU}">Final Project DMV</div></div>
        </div>
      </div>
    </div>
    <div style="position:relative;overflow:hidden;border-radius:24px;height:118px;
         background:linear-gradient(120deg,{DEEP_OCEAN},{WINDSTORM},{DEEP_OCEAN});background-size:220% 220%;
         animation:geser 9s ease infinite, naik .7s ease both">
      <svg viewBox="0 0 700 120" preserveAspectRatio="none" style="position:absolute;top:0;bottom:0;right:0;left:52%;width:48%;height:100%;opacity:.5">
        <path d="{ekg}" fill="none" stroke="{AVALANCHE}" stroke-width="3" stroke-linejoin="round"
              stroke-dasharray="1000" style="animation:ekg 3.2s linear infinite"/>
      </svg>
      <div style="position:absolute;left:26px;top:0;bottom:0;display:flex;align-items:center;gap:16px">
        <div style="width:64px;height:64px;border-radius:20px;background:rgba(255,255,255,.16);display:flex;align-items:center;
             justify-content:center;animation:denyut 1.6s ease infinite">{ikon("heart", "#fff", 32, 2.2)}</div>
        <div style="color:#fff">
          <div class="mn" style="font-weight:800;font-size:22px">Kenali risiko stroke lebih awal</div>
          <div style="font-size:13.5px;opacity:.85;margin-top:3px">Analisis data 5.109 pasien dengan Regresi Logistik dan Random Forest</div>
        </div>
      </div>
      <div style="position:absolute;right:28px;top:22px;animation:melayang 3.5s ease infinite">
        <div style="width:74px;height:74px;border-radius:50%;background:rgba(255,255,255,.14);display:flex;align-items:center;justify-content:center">
          {ikon("cross", "#fff", 30, 2)}</div></div>
    </div>""", 224)


# ---------------------------------------------------------------------
# 4. Data dan model
# ---------------------------------------------------------------------
@st.cache_data
def baca_data():
    """Membaca data bersih hasil notebook. Kalau belum ada, data mentah dibersihkan di sini
    dengan langkah yang sama seperti di notebook."""
    if os.path.exists("data_bersih.csv"):
        return pd.read_csv("data_bersih.csv")
    data = pd.read_csv("healthcare-dataset-stroke-data.csv").drop(columns="id")
    data = data[data["gender"] != "Other"].reset_index(drop=True)
    data["work_type"] = data["work_type"].replace({"Never_worked": "Not_working", "children": "Not_working"})
    latih, _ = train_test_split(data, test_size=0.2, random_state=42, stratify=data["stroke"])
    data["bmi"] = data["bmi"].fillna(latih["bmi"].median())
    return data


@st.cache_data
def baca_hasil_cv():
    if not os.path.exists("hasil_cv.csv"):
        return None
    tabel = pd.read_csv("hasil_cv.csv")
    for kolom in tabel.columns[1:]:
        pecah = tabel[kolom].astype(str).str.split("±", expand=True)
        tabel[kolom + " rata2"] = pecah[0].astype(float)
        tabel[kolom + " sd"] = pecah[1].astype(float) if pecah.shape[1] > 1 else 0.0
    return tabel


def bagi_data(data):
    latih, uji = train_test_split(data, test_size=0.2, random_state=42, stratify=data["stroke"])
    return latih, uji


def latih_cadangan(data):
    """Model cadangan: dipakai jika paket_model.pkl tidak ada atau tidak bisa dibuka
    (misalnya karena versi library berbeda). Pengaturannya sama dengan model terpilih di notebook."""
    latih, _ = bagi_data(data)
    X, y = latih[KATEGORI + ANGKA], latih["stroke"]
    model = Pipeline([
        ("siapkan", ColumnTransformer([
            ("kategori", OneHotEncoder(drop="first", sparse_output=False), KATEGORI),
            ("angka", StandardScaler(), ANGKA)], verbose_feature_names_out=False)),
        ("model", RandomForestClassifier(n_estimators=200, class_weight="balanced", min_samples_leaf=10,
                                         random_state=42, n_jobs=-1)),
    ])
    lipatan = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    peluang = cross_val_predict(model, X, y, cv=lipatan, method="predict_proba")[:, 1]
    presisi, recall, batas = precision_recall_curve(y, peluang)
    threshold = float(batas[recall[:-1] >= 0.80].max())
    model.fit(X, y)
    return {"model": model, "nama_model": "Random Forest + class_weight", "threshold": threshold,
            "fitur": KATEGORI + ANGKA, "umur_maks": float(data["age"].max()), "cadangan": True}


@st.cache_resource
def baca_model(_data):
    if os.path.exists("paket_model.pkl"):
        try:
            paket = joblib.load("paket_model.pkl")
            paket["model"].predict_proba(_data[paket["fitur"]].head(3))   # uji coba
            paket["cadangan"] = False
            return paket
        except Exception:
            pass
    return latih_cadangan(_data)


@st.cache_data
def evaluasi(_paket, data):
    _, uji = bagi_data(data)
    peluang = _paket["model"].predict_proba(uji[_paket["fitur"]])[:, 1]
    tebakan = (peluang >= _paket["threshold"]).astype(int)
    tn, fp, fn, tp = confusion_matrix(uji["stroke"], tebakan).ravel()
    return {
        "Accuracy": accuracy_score(uji["stroke"], tebakan), "Precision": precision_score(uji["stroke"], tebakan),
        "Recall": recall_score(uji["stroke"], tebakan), "F1-score": f1_score(uji["stroke"], tebakan),
        "ROC-AUC": roc_auc_score(uji["stroke"], peluang), "PR-AUC": average_precision_score(uji["stroke"], peluang),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp), "acak": float(uji["stroke"].mean()),
    }


def nama_fitur_id(kolom):
    for asli in KATEGORI:
        if kolom.startswith(asli + "_"):
            nilai = kolom[len(asli) + 1:]
            kunci = int(nilai) if nilai.isdigit() else nilai
            isi = ISI[asli].get(kunci, nilai)
            return NAMA[asli] if isi == "Ya" else f"{NAMA[asli]}: {isi}"
    return NAMA.get(kolom, kolom)


data = baca_data()
paket = baca_model(data)
nilai = evaluasi(paket, data)
hasil_cv = baca_hasil_cv()
batas = paket["threshold"]

# ---------------------------------------------------------------------
# 5. Sidebar
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown(f"""
    <div style="display:flex;align-items:center;gap:10px;margin:4px 0 22px 4px">
      <div style="width:44px;height:44px;border-radius:14px;background:{DEEP_OCEAN};display:flex;align-items:center;justify-content:center">
        <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">{IKON["activity"]}</svg>
      </div>
      <div style="line-height:1.1">
        <div style="font-family:'Manrope',sans-serif;font-weight:800;font-size:19px;color:{DEEP_OCEAN}">StrokeCare</div>
        <div style="font-size:12px;color:{WINDSTORM}">Analytics</div>
      </div>
    </div>
    <div style="display:flex;align-items:center;gap:12px;background:{AVALANCHE};border-radius:16px;padding:12px 14px;margin-bottom:18px">
      <div style="width:38px;height:38px;border-radius:12px;background:{DEEP_OCEAN};display:flex;align-items:center;justify-content:center;flex:0 0 38px">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{IKON["heart"]}</svg>
      </div>
      <div style="font-size:13px;color:{DEEP_OCEAN};line-height:1.25"><b>Kenali gejala stroke</b><br>Wajah mencong, lengan lemah, bicara pelo: segera ke IGD</div>
    </div>
    <div style="font-size:11.5px;letter-spacing:.08em;color:{ABU};margin:0 0 6px 6px">MENU</div>
    """, unsafe_allow_html=True)
    menu = st.radio("Menu", ["Beranda", "Eksplorasi Data", "Performa Model", "Cek Risiko Stroke", "Tentang Proyek"],
                    label_visibility="collapsed")
    st.markdown(f"""
    <div style="margin-top:26px;background:linear-gradient(160deg,{AVALANCHE},#FFFFFF);border:1px solid #E4EEF4;border-radius:20px;padding:18px;text-align:center">
      <svg width="86" height="86" viewBox="0 0 86 86">
        <circle cx="43" cy="43" r="40" fill="{MELTING_ICE}" opacity=".55"/>
        <rect x="24" y="22" width="38" height="46" rx="8" fill="#fff" stroke="{DEEP_OCEAN}" stroke-width="2.5"/>
        <rect x="34" y="17" width="18" height="9" rx="3" fill="{DEEP_OCEAN}"/>
        <path d="M31 46h7l3-7 5 13 3-6h6" fill="none" stroke="{WINDSTORM}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>
      </svg>
      <div style="font-family:'Manrope',sans-serif;font-weight:700;font-size:15px;color:{DEEP_OCEAN};margin-top:6px">Cek risikomu sekarang</div>
      <div style="font-size:12px;color:{ABU};margin-top:3px">Buka menu <b>Cek Risiko Stroke</b></div>
    </div>
    <div style="font-size:11px;color:{ABU};margin-top:16px;text-align:center">Final Project Data Mining dan Visualisasi</div>
    """, unsafe_allow_html=True)

if paket.get("cadangan"):
    st.toast("Model dilatih ulang otomatis karena paket_model.pkl tidak ditemukan atau versinya berbeda.", icon="ℹ️")

# ---------------------------------------------------------------------
# 6. Halaman: Beranda
# ---------------------------------------------------------------------
if menu == "Beranda":
    kepala_halaman("Dashboard", "Ringkasan data pasien dan hasil model prediksi stroke", "Stroke Prediction Dataset")

    jumlah, stroke = len(data), int(data["stroke"].sum())
    tampilkan(kartu_kpi([
        ("users", DEEP_OCEAN, "Total pasien", jumlah, 0, "", "data bersih"),
        ("heart", WINDSTORM, "Pasien stroke", stroke, 0, "", "kasus"),
        ("percent", MELTING_ICE, "Persentase stroke", stroke / jumlah * 100, 1, "%", "sangat tidak seimbang"),
        ("target", SUN_BEAM, "Recall model (data uji)", nilai["Recall"], 2, "", f"{nilai['tp']} dari {nilai['tp'] + nilai['fn']} ditemukan"),
    ]), 182)

    kiri, kanan = st.columns([1.7, 1], gap="medium")
    with kiri:
        with kartu():
            judul_kartu("Makin tua, risiko makin tinggi", "Persentase pasien yang stroke di setiap kelompok umur")
            kelompok = pd.cut(data["age"], [0, 20, 40, 50, 60, 70, 200], right=False,
                              labels=["< 20", "20–39", "40–49", "50–59", "60–69", "70+"])
            persen = data.groupby(kelompok, observed=False)["stroke"].mean() * 100
            warna = [MELTING_ICE] * (len(persen) - 1) + [DEEP_OCEAN]
            tampilkan(grafik_kolom(list(persen.index), list(persen.values), warna,
                                   lambda v: angka_id(v, 1) + "%", 210, garis=stroke / jumlah * 100,
                                   keterangan_garis=f"rata-rata {angka_id(stroke / jumlah * 100, 1)}%"), 270)
    with kanan:
        with kartu():
            judul_kartu("Komposisi pasien", "Stroke dibanding tidak stroke")
            tampilkan(donat([("Tidak stroke", jumlah - stroke, MELTING_ICE), ("Stroke", stroke, DEEP_OCEAN)],
                            angka_id(stroke / jumlah * 100, 1) + "%", "pasien stroke") + f"""
                <div style="display:flex;justify-content:center;gap:18px;margin-top:14px;font-size:13px">
                  <span><span style="display:inline-block;width:11px;height:11px;border-radius:50%;background:{MELTING_ICE};margin-right:6px"></span>Tidak stroke ({angka_id(jumlah - stroke)})</span>
                  <span><span style="display:inline-block;width:11px;height:11px;border-radius:50%;background:{DEEP_OCEAN};margin-right:6px"></span>Stroke ({stroke})</span>
                </div>""", 270)

    kiri, kanan = st.columns([1.7, 1], gap="medium")
    with kiri:
        with kartu():
            judul_kartu("Kondisi kesehatan ikut bicara", "Persentase stroke pada kelompok yang punya kondisi dibanding yang tidak")
            baris = []
            for kolom, ya, tidak, label in [("heart_disease", 1, 0, "Penyakit jantung"), ("hypertension", 1, 0, "Hipertensi")]:
                p = data.groupby(kolom)["stroke"].mean() * 100
                baris += [{"label": f"<b>{label}</b>", "sub": "Ya", "nilai": p[ya], "warna": DEEP_OCEAN, "teks": angka_id(p[ya], 1) + "%"},
                          {"label": "", "sub": "Tidak", "nilai": p[tidak], "warna": MELTING_ICE, "teks": angka_id(p[tidak], 1) + "%"}]
            gula_tinggi = data.loc[data["avg_glucose_level"] >= 200, "stroke"].mean() * 100
            gula_normal = data.loc[data["avg_glucose_level"] < 100, "stroke"].mean() * 100
            baris += [{"label": "<b>Gula darah</b>", "sub": "≥ 200 mg/dL", "nilai": gula_tinggi, "warna": DEEP_OCEAN, "teks": angka_id(gula_tinggi, 1) + "%"},
                      {"label": "", "sub": "< 100 mg/dL", "nilai": gula_normal, "warna": MELTING_ICE, "teks": angka_id(gula_normal, 1) + "%"}]
            tampilkan(grafik_batang(baris, maks=20, lebar_label=140), 290)
    with kanan:
        with kartu():
            judul_kartu("Kemampuan model", f"{paket['nama_model']} di data uji")
            tampilkan(meteran(nilai["Recall"], None, angka_id(nilai["Recall"] * 100) + "%",
                              "pasien stroke berhasil dikenali") + f"""
                <div style="display:flex;gap:10px;margin-top:16px">
                  <div style="flex:1;background:{AVALANCHE};border-radius:16px;padding:10px 12px;text-align:center">
                    <div style="font-size:12px;color:{ABU}">ROC-AUC</div>
                    <div class="mn" style="font-weight:800;font-size:20px" data-hitung="{nilai['ROC-AUC']}" data-des="2">0</div></div>
                  <div style="flex:1;background:{AVALANCHE};border-radius:16px;padding:10px 12px;text-align:center">
                    <div style="font-size:12px;color:{ABU}">PR-AUC</div>
                    <div class="mn" style="font-weight:800;font-size:20px" data-hitung="{nilai['PR-AUC']}" data-des="2">0</div></div>
                  <div style="flex:1;background:{SUN_BEAM};border-radius:16px;padding:10px 12px;text-align:center">
                    <div style="font-size:12px;color:{ABU}">Batas</div>
                    <div class="mn" style="font-weight:800;font-size:20px">{angka_id(batas, 2)}</div></div>
                </div>""", 290)

# ---------------------------------------------------------------------
# 7. Halaman: Eksplorasi Data
# ---------------------------------------------------------------------
elif menu == "Eksplorasi Data":
    kepala_halaman("Eksplorasi Data", "Lihat hubungan setiap faktor dengan stroke secara interaktif", "Summary statistics")

    with kartu():
        judul_kartu("Saring data", "Pilih rentang umur dan jenis kelamin. Semua grafik di halaman ini ikut berubah.")
        a, b = st.columns([2, 1])
        rentang = a.slider("Rentang umur (tahun)", 0, int(data["age"].max()) + 1, (0, int(data["age"].max()) + 1))
        jk = b.multiselect("Jenis kelamin", ["Laki-laki", "Perempuan"], default=["Laki-laki", "Perempuan"])
    kode_jk = [k for k, v in ISI["gender"].items() if v in jk] or list(ISI["gender"])
    saring = data[data["age"].between(*rentang) & data["gender"].isin(kode_jk)]

    if len(saring) == 0:
        st.warning("Tidak ada pasien dengan pilihan tersebut. Coba perlebar rentang umur.")
        st.stop()

    tampilkan(kartu_kpi([
        ("users", DEEP_OCEAN, "Pasien terpilih", len(saring), 0, "", f"dari {angka_id(len(data))}"),
        ("heart", WINDSTORM, "Pasien stroke", int(saring["stroke"].sum()), 0, "", "kasus"),
        ("percent", MELTING_ICE, "Persentase stroke", saring["stroke"].mean() * 100, 1, "%", "di data terpilih"),
        ("activity", SUN_BEAM, "Median umur", saring["age"].median(), 0, " th", "tahun"),
    ]), 182)

    kiri, kanan = st.columns([1, 1], gap="medium")
    with kiri:
        with kartu():
            judul_kartu("Persentase stroke per kelompok", "Batang paling gelap = kelompok dengan persentase tertinggi")
            kolom = st.selectbox("Pilih faktor", list(ISI), format_func=lambda k: NAMA[k])
            ringkas = saring.groupby(kolom)["stroke"].agg(["mean", "size"]).sort_values("mean", ascending=False)
            baris = [{"label": ISI[kolom].get(i, i), "sub": f"{angka_id(n)} pasien", "nilai": m * 100,
                      "warna": DEEP_OCEAN if j == 0 else MELTING_ICE, "teks": angka_id(m * 100, 1) + "%"}
                     for j, (i, (m, n)) in enumerate(ringkas.iterrows())]
            tampilkan(grafik_batang(baris, maks=max(b["nilai"] for b in baris) * 1.1 or 1, lebar_label=170),
                      60 + 52 * len(baris))
    with kanan:
        with kartu():
            judul_kartu("Sebaran angka menurut status stroke", "Persentase pasien di setiap rentang nilai, dibandingkan per kelompok")
            var = st.selectbox("Pilih variabel", ANGKA, format_func=lambda k: f"{NAMA[k]} ({SATUAN[k]})")
            tepi = np.linspace(saring[var].min(), saring[var].max(), 9)
            potong = pd.cut(saring[var], tepi, include_lowest=True)
            tabel = (pd.crosstab(potong, saring["stroke"], normalize="columns") * 100).reindex(columns=[0, 1], fill_value=0)
            label = [f"{angka_id(i.left)}–{angka_id(i.right)}" for i in tabel.index]
            kolom_html = ""
            maks = tabel.values.max() * 1.15 or 1
            for i, l in enumerate(label):
                batang = ""
                for k, w in [(0, MELTING_ICE), (1, DEEP_OCEAN)]:
                    t = tabel.iloc[i][k] / maks * 100
                    batang += (f'<div style="flex:1;height:{t:.1f}%;background:{w};border-radius:6px 6px 3px 3px;transform-origin:bottom;'
                               f'animation:tumbuhY 1s cubic-bezier(.2,.8,.2,1) {i * .06:.2f}s both"></div>')
                kolom_html += f"""
                <div style="flex:1;display:flex;flex-direction:column;align-items:center;min-width:0">
                  <div style="height:190px;width:80%;display:flex;gap:3px;align-items:flex-end">{batang}</div>
                  <div style="margin-top:8px;font-size:11px;color:{ABU};text-align:center;line-height:1.15">{l}</div>
                </div>"""
            tampilkan(f"""
                <div style="display:flex;gap:4px">{kolom_html}</div>
                <div style="display:flex;justify-content:center;gap:18px;margin-top:14px;font-size:13px">
                  <span><span style="display:inline-block;width:11px;height:11px;border-radius:3px;background:{MELTING_ICE};margin-right:6px"></span>Tidak stroke</span>
                  <span><span style="display:inline-block;width:11px;height:11px;border-radius:3px;background:{DEEP_OCEAN};margin-right:6px"></span>Stroke</span>
                </div>""", 290)
            med = saring.groupby("stroke")[var].median()
            st.caption(f"Median {NAMA[var].lower()}: stroke {angka_id(med.get(1, np.nan), 1)} vs tidak stroke "
                       f"{angka_id(med.get(0, np.nan), 1)} {SATUAN[var]}")

    with kartu():
        judul_kartu("Statistik ringkas", "Nilai rata-rata, median, terkecil, dan terbesar untuk data angka")
        stat = saring.groupby("stroke")[ANGKA].agg(["mean", "median", "min", "max"]).T.round(1)
        stat.columns = ["Tidak stroke", "Stroke"][:len(stat.columns)]
        stat.index = [f"{NAMA[a]} · {dict(mean='rata-rata', median='median', min='terkecil', max='terbesar')[b]}"
                      for a, b in stat.index]
        st.dataframe(stat, width="stretch")

# ---------------------------------------------------------------------
# 8. Halaman: Performa Model
# ---------------------------------------------------------------------
elif menu == "Performa Model":
    kepala_halaman("Performa Model", "Perbandingan 4 kombinasi model dan hasil model terpilih di data uji",
                   paket["nama_model"])

    tampilkan(kartu_kpi([
        ("search", DEEP_OCEAN, "Recall", nilai["Recall"], 2, "", "pasien stroke dikenali"),
        ("target", WINDSTORM, "ROC-AUC", nilai["ROC-AUC"], 2, "", "kemampuan membedakan"),
        ("activity", MELTING_ICE, "PR-AUC", nilai["PR-AUC"], 2, "", f"menebak asal {angka_id(nilai['acak'], 2)}"),
        ("check", SUN_BEAM, "Precision", nilai["Precision"], 2, "", "yang dicurigai benar stroke"),
    ]), 182)

    kiri, kanan = st.columns([1.35, 1], gap="medium")
    with kiri:
        with kartu():
            judul_kartu("Hasil 5-fold cross-validation", "Rata-rata ± simpangan baku di data latih. Garis hitam = rentang simpangan baku.")
            if hasil_cv is None:
                st.info("File hasil_cv.csv belum ada. Jalankan notebook sampai bagian deployment untuk membuatnya.")
            else:
                ukuran = st.radio("Ukuran", ["PR-AUC", "ROC-AUC", "Recall", "Precision", "F1-score"], horizontal=True)
                urut = hasil_cv.sort_values(ukuran + " rata2", ascending=False).reset_index(drop=True)
                baris = [{"label": r["Model"].replace("Regresi Logistik", "Logistik").replace("Random Forest", "Forest"),
                          "nilai": r[ukuran + " rata2"], "sd": r[ukuran + " sd"],
                          "warna": DEEP_OCEAN if r["Model"] == paket["nama_model"] else MELTING_ICE,
                          "teks": angka_id(r[ukuran + " rata2"], 3)} for _, r in urut.iterrows()]
                tampilkan(grafik_batang(baris, maks=max(b["nilai"] + b["sd"] for b in baris) * 1.08,
                                        lebar_label=190, lebar_nilai=60), 250)
                st.caption("Batang biru tua = model yang dipakai di aplikasi. Model dipilih dari PR-AUC tertinggi.")
    with kanan:
        with kartu():
            judul_kartu("Dari 50 pasien stroke di data uji", f"Batas keputusan {angka_id(batas, 2)} dipilih lewat cross-validation")
            total = nilai["tp"] + nilai["fn"]
            orang = "".join(
                f'<svg width="24" height="24" viewBox="0 0 24 24" style="animation:pudar .25s ease {k * .025:.3f}s both">'
                f'<circle cx="12" cy="7" r="4" fill="{DEEP_OCEAN if k < nilai["tp"] else MELTING_ICE}"/>'
                f'<path d="M4 22v-2a6 6 0 0 1 6-6h4a6 6 0 0 1 6 6v2z" fill="{DEEP_OCEAN if k < nilai["tp"] else MELTING_ICE}"/></svg>'
                for k in range(total))
            tampilkan(f"""
                <div style="display:flex;align-items:baseline;gap:8px">
                  <span class="mn" style="font-weight:800;font-size:40px" data-hitung="{nilai['tp']}">0</span>
                  <span style="font-size:15px;color:{ABU}">dari {total} pasien stroke ditemukan</span></div>
                <div style="display:grid;grid-template-columns:repeat(10,24px);gap:6px 7px;margin:12px 0 14px 0">{orang}</div>
                <div style="display:flex;gap:10px">
                  <div style="flex:1;background:{AVALANCHE};border-radius:14px;padding:9px 12px">
                    <div style="font-size:12px;color:{ABU}">Terlewat</div><div class="mn" style="font-weight:800;font-size:20px">{nilai['fn']} pasien</div></div>
                  <div style="flex:1;background:{SUN_BEAM};border-radius:14px;padding:9px 12px">
                    <div style="font-size:12px;color:{ABU}">Salah curiga</div><div class="mn" style="font-weight:800;font-size:20px">{nilai['fp']} dari {nilai['fp'] + nilai['tn']}</div></div>
                </div>""", 312)

    kiri, kanan = st.columns([1, 1.35], gap="medium")
    with kiri:
        with kartu():
            judul_kartu("Confusion matrix", "Kenyataan (baris) dibanding tebakan model (kolom)")
            sel = [("Tidak stroke", "ditebak tidak stroke", nilai["tn"], AVALANCHE, BLACK_PINE),
                   ("Tidak stroke", "ditebak stroke", nilai["fp"], SUN_BEAM, BLACK_PINE),
                   ("Stroke", "ditebak tidak stroke", nilai["fn"], MELTING_ICE, BLACK_PINE),
                   ("Stroke", "ditebak stroke", nilai["tp"], DEEP_OCEAN, "#FFFFFF")]
            kotak = "".join(
                f'<div style="background:{w};color:{t};border-radius:18px;padding:16px;animation:naik .6s ease {i * .12:.2f}s both">'
                f'<div style="font-size:12px;opacity:.8">{a}, {b}</div>'
                f'<div class="mn" style="font-weight:800;font-size:30px;margin-top:4px" data-hitung="{v}">0</div></div>'
                for i, (a, b, v, w, t) in enumerate(sel))
            tampilkan(f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px">{kotak}</div>', 250)
    with kanan:
        with kartu():
            mdl = paket["model"].named_steps["model"] if hasattr(paket["model"], "named_steps") else None
            try:
                nama_kolom = paket["model"].named_steps["siapkan"].get_feature_names_out()
            except Exception:
                nama_kolom = None
            if mdl is not None and nama_kolom is not None and hasattr(mdl, "feature_importances_"):
                judul_kartu("Faktor paling berpengaruh", "Feature importance Random Forest (total = 1)")
                seri = pd.Series(mdl.feature_importances_, index=nama_kolom).sort_values(ascending=False).head(7)
                baris = [{"label": nama_fitur_id(k), "nilai": v, "warna": DEEP_OCEAN if i < 3 else MELTING_ICE,
                          "teks": angka_id(v, 2)} for i, (k, v) in enumerate(seri.items())]
            elif mdl is not None and nama_kolom is not None and hasattr(mdl, "coef_"):
                judul_kartu("Faktor paling berpengaruh", "Odds ratio Regresi Logistik (di atas 1 = menaikkan risiko)")
                seri = pd.Series(np.exp(mdl.coef_[0]), index=nama_kolom).sort_values(ascending=False).head(7)
                baris = [{"label": nama_fitur_id(k), "nilai": v, "warna": DEEP_OCEAN if i < 3 else MELTING_ICE,
                          "teks": angka_id(v, 2)} for i, (k, v) in enumerate(seri.items())]
            else:
                baris = []
            if baris:
                tampilkan(grafik_batang(baris, lebar_label=190), 60 + 40 * len(baris))
            else:
                st.info("Rincian faktor tidak tersedia untuk model ini.")

    if hasil_cv is not None:
        with kartu():
            judul_kartu("Tabel lengkap cross-validation", "Rata-rata ± simpangan baku dari 5 lipatan")
            st.dataframe(hasil_cv[["Model", "PR-AUC", "ROC-AUC", "Recall", "Precision", "F1-score"]].set_index("Model"),
                         width="stretch")

# ---------------------------------------------------------------------
# 9. Halaman: Cek Risiko Stroke
# ---------------------------------------------------------------------
elif menu == "Cek Risiko Stroke":
    kepala_halaman("Cek Risiko Stroke", "Isi data kesehatan, lalu lihat perkiraan skor risiko dari model",
                   f"Batas keputusan {angka_id(batas * 100)}%")

    kiri, kanan = st.columns([1.15, 1], gap="medium")
    with kiri:
        with kartu():
            judul_kartu("Data kesehatan", "Semua data hanya diproses di aplikasi ini dan tidak disimpan")
            umur_maks = int(paket.get("umur_maks", 82))
            with st.form("form_risiko"):
                a, b = st.columns(2)
                age = a.slider("Umur (tahun)", 1, umur_maks, 50, help=f"Data latih hanya berisi umur sampai {umur_maks} tahun")
                avg_glucose_level = b.number_input("Rata-rata gula darah (mg/dL)", 50.0, 300.0, 100.0, step=1.0,
                                                   help="Di data, kadar gula darah berkisar 55 sampai 272 mg/dL")
                bmi = a.number_input("BMI (kg/m²)", 10.0, 70.0, 25.0, step=0.1, help="BMI = berat (kg) / tinggi² (m)")
                smoking = b.selectbox("Status merokok", list(ISI["smoking_status"].values()))
                hyper = a.radio("Punya hipertensi?", ["Tidak", "Ya"], horizontal=True)
                heart = b.radio("Punya penyakit jantung?", ["Tidak", "Ya"], horizontal=True)
                married = a.radio("Pernah menikah?", ["Tidak", "Ya"], horizontal=True)
                work = b.selectbox("Jenis pekerjaan", list(ISI["work_type"].values()))
                kirim = st.form_submit_button("Cek risiko sekarang", width="stretch")
            if kirim:
                balik = lambda kolom, teks: {v: k for k, v in ISI[kolom].items()}[teks]
                masukan = pd.DataFrame([{
                    "hypertension": balik("hypertension", hyper), "heart_disease": balik("heart_disease", heart),
                    "ever_married": balik("ever_married", married), "work_type": balik("work_type", work),
                    "smoking_status": balik("smoking_status", smoking),
                    "age": float(age), "avg_glucose_level": avg_glucose_level, "bmi": bmi,
                }])[paket["fitur"]]
                st.session_state["hasil"] = {
                    "skor": float(paket["model"].predict_proba(masukan)[0, 1]),
                    "umur": age, "gula": avg_glucose_level, "bmi": bmi, "hiper": hyper, "jantung": heart,
                    "rokok": smoking,
                }

    with kanan:
        with kartu():
            judul_kartu("Hasil perkiraan", "Skor dari model, dibandingkan dengan batas keputusan")
            hasil = st.session_state.get("hasil")
            if not hasil:
                tampilkan(meteran(0, batas, "–", "isi data lalu tekan tombol", MELTING_ICE) + f"""
                    <div style="margin-top:18px;background:{AVALANCHE};border-radius:16px;padding:14px 16px;font-size:13.5px;color:{DEEP_OCEAN}">
                      Skor di atas batas berarti model mencurigai risiko stroke. Batas dipilih agar sekitar 80% pasien stroke di data latih bisa dikenali.
                    </div>""", 330)
            else:
                skor = hasil["skor"]
                tinggi_risiko = skor >= batas
                warna = DEEP_OCEAN if tinggi_risiko else WINDSTORM
                status = "Perlu perhatian" if tinggi_risiko else "Risiko rendah"
                pesan = ("Skor di atas batas. Sebaiknya periksa lebih lanjut ke tenaga kesehatan."
                         if tinggi_risiko else "Skor di bawah batas. Tetap jaga pola hidup sehat dan cek kesehatan rutin.")
                faktor = []
                if hasil["umur"] >= 60:
                    faktor.append(("Umur 60 tahun ke atas", "faktor paling kuat di data ini"))
                if hasil["hiper"] == "Ya":
                    faktor.append(("Hipertensi", "kontrol tekanan darah secara rutin"))
                if hasil["jantung"] == "Ya":
                    faktor.append(("Penyakit jantung", "ikuti pengobatan dan kontrol dokter"))
                if hasil["gula"] >= 140:
                    faktor.append(("Gula darah tinggi", "periksa kemungkinan diabetes"))
                if hasil["bmi"] >= 30:
                    faktor.append(("BMI 30 ke atas", "jaga berat badan dan aktif bergerak"))
                if hasil["rokok"] == "Masih merokok":
                    faktor.append(("Masih merokok", "berhenti merokok menurunkan risiko"))
                daftar = "".join(
                    f'<div style="display:flex;gap:10px;align-items:center;margin:8px 0;animation:naik .5s ease {0.4 + i * .1:.1f}s both">'
                    f'{bulat_ikon("alert", SUN_BEAM, DEEP_OCEAN, 32, 16)}<div style="font-size:13.5px"><b>{a}</b>'
                    f'<span style="color:{ABU}"> · {b}</span></div></div>' for i, (a, b) in enumerate(faktor)
                ) or f'<div style="font-size:13.5px;color:{ABU};margin-top:6px">Tidak ada faktor risiko menonjol dari data yang diisi.</div>'
                tampilkan(meteran(skor, batas, angka_id(skor * 100) + "%", "skor risiko", warna) + f"""
                    <div style="text-align:center;margin-top:10px">
                      <span class="chip" style="background:{warna};color:#fff;font-size:14px">{ikon("alert" if tinggi_risiko else "check", "#fff", 16)}{status}</span>
                      <div style="font-size:13.5px;color:{ABU};margin-top:8px">{pesan}</div>
                    </div>
                    <div style="margin-top:14px;font-family:'Manrope',sans-serif;font-weight:700;font-size:15px">Faktor yang perlu diperhatikan</div>
                    {daftar}""", 330 + 46 * max(len(faktor), 1))
            st.caption("Skor ini adalah hasil model statistik dari data latih, bukan diagnosis dokter.")

# ---------------------------------------------------------------------
# 10. Halaman: Tentang Proyek
# ---------------------------------------------------------------------
else:
    kepala_halaman("Tentang Proyek", "Latar belakang, tujuan, dan alur analisis", "Final Project DMV")

    kiri, kanan = st.columns([1, 1], gap="medium")
    with kiri:
        with kartu():
            judul_kartu("Latar belakang")
            st.write("Stroke sering datang tiba-tiba, padahal tandanya, seperti umur lanjut, hipertensi, penyakit jantung, "
                     "dan gula darah tinggi, sering sudah ada sejak lama. Proyek ini memakai data kesehatan untuk "
                     "membangun model yang memperkirakan risiko stroke, lalu memasangnya di aplikasi ini agar mudah dicoba.")
            judul_kartu("Pertanyaan yang dijawab")
            tampilkan("".join(
                f'<div style="display:flex;gap:12px;align-items:center;background:{AVALANCHE};border-radius:16px;padding:10px 14px;'
                f'margin:8px 0;animation:naik .5s ease {i * .1:.1f}s both"><div class="mn" style="width:34px;height:34px;border-radius:50%;'
                f'background:{DEEP_OCEAN};color:#fff;display:flex;align-items:center;justify-content:center;font-weight:800;flex:0 0 34px">{i + 1}</div>'
                f'<div style="font-size:14px;font-weight:500">{q}</div></div>'
                for i, q in enumerate(["Seperti apa profil pasien stroke?", "Faktor apa yang paling berhubungan dengan stroke?",
                                       "Model mana yang lebih baik?", "Bagaimana agar hasilnya bisa dipakai publik?"])), 290)
    with kanan:
        with kartu():
            judul_kartu("Alur analisis")
            langkah = [("Preprocessing", "Hapus id dan gender Other, gabung Never_worked + children, isi BMI dengan median data latih"),
                       ("Eksplorasi", "Statistik ringkas dan visualisasi"),
                       ("Seleksi fitur", "Chi-Square dan Mann-Whitney di data latih, 8 fitur terpilih"),
                       ("Modeling", "Regresi Logistik dan Random Forest, masing-masing dengan SMOTENC dan class_weight"),
                       ("Evaluasi", "5-fold cross-validation, PR-AUC sebagai penentu, lalu diuji di data uji"),
                       ("Deployment", "Aplikasi Streamlit ini")]
            tampilkan("".join(
                f'<div style="display:flex;gap:14px;animation:naik .5s ease {i * .1:.1f}s both">'
                f'<div style="display:flex;flex-direction:column;align-items:center">'
                f'<div class="mn" style="width:32px;height:32px;border-radius:50%;background:{DEEP_OCEAN if i < 5 else WINDSTORM};color:#fff;'
                f'display:flex;align-items:center;justify-content:center;font-weight:800;font-size:14px">{i + 1}</div>'
                + (f'<div style="width:2px;flex:1;background:{MELTING_ICE};margin:3px 0"></div>' if i < 5 else "") +
                f'</div><div style="padding-bottom:12px"><div style="font-weight:600;font-size:14.5px">{t}</div>'
                f'<div style="font-size:13px;color:{ABU}">{d}</div></div></div>'
                for i, (t, d) in enumerate(langkah)), 420)

    with kartu():
        judul_kartu("Sumber data dan tim")
        st.write("Data: Stroke Prediction Dataset (fedesoriano, Kaggle), 5.110 pasien dan 12 kolom. "
                 "Disusun oleh Kelompok X: Lorem Ipsum, Dolor Sit, Amet Consectetur.")
