# =====================================================================
#  StrokeCare Analytics  (versi animasi & interaktif)
#  Aplikasi Streamlit untuk Final Project Data Mining dan Visualisasi
#  Prediksi Risiko Stroke (Stroke Prediction Dataset, Kaggle)
#
#  Semua grafik dan ilustrasi dibuat sendiri dengan HTML + CSS + sedikit
#  JavaScript (tanpa library grafik luar), jadi ringan dan mudah diedit.
# =====================================================================
import html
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
LATAR = "#F2F8FB"     # latar halaman
ABU = "#5B6B78"       # teks keterangan
MERAH = "#E0606A"     # jantung, darah, dan peringatan darurat
MERAH_MUDA = "#F8D3D6"
KUNING = "#E8B04B"    # tingkat "perlu perhatian"
HIJAU = "#4FA37B"     # kondisi baik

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


def atr(teks):
    """Mengamankan teks yang dimasukkan ke atribut HTML (tooltip / info)."""
    return html.escape(str(teks), quote=True)


def angka_id(x, des=0):
    """Format angka gaya Indonesia: 5.109 dan 4,9."""
    teks = f"{x:,.{des}f}"
    return teks.replace(",", "#").replace(".", ",").replace("#", ".")


# ---------------------------------------------------------------------
# 2. Animasi (keyframes) yang dipakai di halaman utama DAN di dalam komponen
# ---------------------------------------------------------------------
KEYFRAMES = """
@keyframes naik { from { opacity: 0; transform: translateY(16px); } to { opacity: 1; transform: none; } }
@keyframes muncul { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }
@keyframes tumbuhY { from { transform: scaleY(0); } to { transform: scaleY(1); } }
@keyframes tumbuhX { from { transform: scaleX(0); } to { transform: scaleX(1); } }
@keyframes pudar { from { opacity: 0; } to { opacity: 1; } }
@keyframes denyut { 0%,100% { transform: scale(1); } 15% { transform: scale(1.12); } 30% { transform: scale(1); } 45% { transform: scale(1.08); } }
@keyframes riak { from { transform: scale(.55); opacity: .8; } to { transform: scale(1.5); opacity: 0; } }
@keyframes ekg { from { stroke-dashoffset: 1000; } to { stroke-dashoffset: 0; } }
@keyframes garisJalan { from { stroke-dashoffset: 70; } to { stroke-dashoffset: 0; } }
@keyframes geser { 0% { background-position: 0% 50%; } 50% { background-position: 100% 50%; } 100% { background-position: 0% 50%; } }
@keyframes melayang { 0%,100% { transform: translateY(0); } 50% { transform: translateY(-7px); } }
@keyframes isi { from { stroke-dashoffset: var(--panjang); } }
@keyframes putar { to { transform: rotate(360deg); } }
@keyframes ayun { 0%,100% { transform: rotate(-10deg); } 50% { transform: rotate(10deg); } }
@keyframes ayunJarum { 0%,100% { transform: rotate(-55deg); } 50% { transform: rotate(35deg); } }
@keyframes kedip { 0%,100% { opacity: .15; } 50% { opacity: 1; } }
@keyframes asap { 0% { transform: translateY(0); opacity: .8; } 100% { transform: translateY(-16px); opacity: 0; } }
@keyframes alir { from { transform: translateX(-16px); } to { transform: translateX(78px); } }
@keyframes ombak { 0%,100% { transform: translateY(2px); } 50% { transform: translateY(-2px); } }
@keyframes zzz { 0% { opacity: 0; transform: translate(0,0); } 30% { opacity: 1; } 100% { opacity: 0; transform: translate(9px,-16px); } }
@keyframes sirene { 0%,48% { opacity: 1; } 50%,100% { opacity: .25; } }
@keyframes gelembung { from { transform: translateY(0); opacity: .9; } to { transform: translateY(-20px); opacity: 0; } }
@keyframes darurat { 0%,100% { box-shadow: 0 0 0 0 rgba(224,96,106,.55); } 50% { box-shadow: 0 0 0 12px rgba(224,96,106,0); } }
"""

# ---------------------------------------------------------------------
# 3. Ilustrasi kesehatan bergerak (SVG buatan sendiri)
#    Pemakaian: ilustrasi("jantung", 56)
# ---------------------------------------------------------------------
_TENGAH = "transform-box:fill-box;transform-origin:center;"
SVG_ILUSTRASI = {
    # jantung berdetak + gelombang denyut + garis EKG
    "jantung": f"""
      <circle cx="32" cy="34" r="22" fill="{MERAH_MUDA}" style="{_TENGAH}animation:riak 1.8s ease-out infinite"/>
      <circle cx="32" cy="34" r="22" fill="{MERAH_MUDA}" style="{_TENGAH}animation:riak 1.8s ease-out .9s infinite"/>
      <path d="M32 54C14 42 7 31 13 21c5-8 15-7 19 1 4-8 14-9 19-1 6 10-1 21-19 33z" fill="{MERAH}"
            style="{_TENGAH}animation:denyut 1.2s ease-in-out infinite"/>
      <path d="M16 34h8l3-6 4 11 3-8h3l2 3h9" stroke="#fff" stroke-width="2.4" stroke-linecap="round"
            stroke-linejoin="round" stroke-dasharray="70" style="animation:garisJalan 1.6s linear infinite"/>""",
    # otak dengan sinyal saraf berkedip
    "otak": f"""
      <g style="animation:melayang 3.4s ease-in-out infinite">
        <path d="M31 12c-6-4-15 0-15 7-6 1-9 7-6 12-4 4-1 11 4 12 1 6 8 9 13 6 2 2 4 2 4 2z" fill="{MERAH_MUDA}" stroke="{DEEP_OCEAN}" stroke-width="2.2" stroke-linejoin="round"/>
        <path d="M33 12c6-4 15 0 15 7 6 1 9 7 6 12 4 4 1 11-4 12-1 6-8 9-13 6-2 2-4 2-4 2z" fill="{MERAH_MUDA}" stroke="{DEEP_OCEAN}" stroke-width="2.2" stroke-linejoin="round"/>
        <path d="M20 24c4 0 6 3 6 6M18 36c4-1 7 1 8 4M44 24c-4 0-6 3-6 6M46 36c-4-1-7 1-8 4" stroke="{DEEP_OCEAN}" stroke-width="1.8" stroke-linecap="round"/>
        <circle cx="22" cy="28" r="2.6" fill="{WINDSTORM}" style="animation:kedip 1.6s ease-in-out infinite"/>
        <circle cx="42" cy="22" r="2.6" fill="{WINDSTORM}" style="animation:kedip 1.6s ease-in-out .4s infinite"/>
        <circle cx="44" cy="40" r="2.6" fill="{WINDSTORM}" style="animation:kedip 1.6s ease-in-out .8s infinite"/>
        <circle cx="20" cy="42" r="2.6" fill="{WINDSTORM}" style="animation:kedip 1.6s ease-in-out 1.2s infinite"/>
      </g>""",
    # tetes darah (gula darah)
    "tetes": f"""
      <ellipse cx="32" cy="56" rx="14" ry="3" fill="{MERAH_MUDA}" style="{_TENGAH}animation:riak 2s ease-out infinite"/>
      <g style="animation:melayang 2.4s ease-in-out infinite">
        <path d="M32 6S15 27 15 39a17 17 0 0 0 34 0C49 27 32 6 32 6z" fill="{MERAH}"/>
        <path d="M24 38a8 8 0 0 0 6 9" stroke="#fff" stroke-width="3" stroke-linecap="round" opacity=".7"/>
        <circle cx="38" cy="30" r="2" fill="#fff" style="animation:gelembung 2s ease-in infinite"/>
        <circle cx="34" cy="40" r="1.6" fill="#fff" style="animation:gelembung 2s ease-in .7s infinite"/>
      </g>""",
    # tensimeter dengan jarum berayun
    "tensi": f"""
      <path d="M8 44a24 24 0 0 1 48 0" stroke="{MELTING_ICE}" stroke-width="7" stroke-linecap="round"/>
      <path d="M42 22a24 24 0 0 1 14 22" stroke="{MERAH}" stroke-width="7" stroke-linecap="round"/>
      <path d="M8 44a24 24 0 0 1 9-19" stroke="{HIJAU}" stroke-width="7" stroke-linecap="round"/>
      <line x1="32" y1="44" x2="32" y2="24" stroke="{DEEP_OCEAN}" stroke-width="3.2" stroke-linecap="round"
            style="transform-origin:32px 44px;animation:ayunJarum 2.6s ease-in-out infinite"/>
      <circle cx="32" cy="44" r="4.5" fill="{DEEP_OCEAN}"/>
      <rect x="22" y="50" width="20" height="8" rx="4" fill="{AVALANCHE}" stroke="{DEEP_OCEAN}" stroke-width="1.6"/>""",
    # timbangan badan (BMI)
    "timbangan": f"""
      <rect x="10" y="18" width="44" height="38" rx="10" fill="#fff" stroke="{DEEP_OCEAN}" stroke-width="2.4"/>
      <circle cx="32" cy="33" r="10" fill="{AVALANCHE}" stroke="{WINDSTORM}" stroke-width="2"/>
      <line x1="32" y1="33" x2="32" y2="25" stroke="{MERAH}" stroke-width="2.6" stroke-linecap="round"
            style="transform-origin:32px 33px;animation:ayunJarum 2.2s ease-in-out infinite"/>
      <circle cx="32" cy="33" r="2.2" fill="{DEEP_OCEAN}"/>
      <rect x="18" y="47" width="10" height="5" rx="2.5" fill="{MELTING_ICE}"/><rect x="36" y="47" width="10" height="5" rx="2.5" fill="{MELTING_ICE}"/>""",
    # rokok dicoret, asapnya memudar
    "rokok": f"""
      <path d="M14 30c-3-4 3-6 0-10" stroke="{ABU}" stroke-width="2" stroke-linecap="round" style="animation:asap 2s ease-out infinite"/>
      <path d="M20 30c-3-4 3-6 0-10" stroke="{ABU}" stroke-width="2" stroke-linecap="round" style="animation:asap 2s ease-out .7s infinite"/>
      <rect x="11" y="34" width="34" height="8" rx="2" fill="#fff" stroke="{DEEP_OCEAN}" stroke-width="2"/>
      <rect x="45" y="34" width="9" height="8" rx="2" fill="{KUNING}" stroke="{DEEP_OCEAN}" stroke-width="2"/>
      <rect x="9" y="35" width="4" height="6" rx="1" fill="{MERAH}" style="animation:kedip 1.2s ease-in-out infinite"/>
      <circle cx="32" cy="38" r="25" stroke="{MERAH}" stroke-width="4"/><line x1="14" y1="20" x2="50" y2="56" stroke="{MERAH}" stroke-width="4" stroke-linecap="round"/>""",
    # jam tangan pengukur detak (aktivitas fisik)
    "aktivitas": f"""
      <rect x="23" y="4" width="18" height="12" rx="3" fill="{MELTING_ICE}"/><rect x="23" y="48" width="18" height="12" rx="3" fill="{MELTING_ICE}"/>
      <rect x="12" y="14" width="40" height="36" rx="11" fill="{DEEP_OCEAN}"/>
      <path d="M17 33h7l3-7 4 13 4-10 2 4h10" stroke="#fff" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"
            stroke-dasharray="70" style="animation:garisJalan 1.4s linear infinite"/>
      <circle cx="44" cy="22" r="2.6" fill="{MERAH}" style="animation:kedip 1s ease-in-out infinite"/>""",
    # stetoskop berayun
    "stetoskop": f"""
      <g style="transform-origin:32px 6px;animation:ayun 3s ease-in-out infinite">
        <path d="M20 8v14a12 12 0 0 0 24 0V8" stroke="{DEEP_OCEAN}" stroke-width="3" stroke-linecap="round"/>
        <circle cx="20" cy="8" r="2.6" fill="{DEEP_OCEAN}"/><circle cx="44" cy="8" r="2.6" fill="{DEEP_OCEAN}"/>
        <path d="M32 34v8a9 9 0 0 0 18 0v-4" stroke="{DEEP_OCEAN}" stroke-width="3" stroke-linecap="round"/>
        <circle cx="50" cy="34" r="6.5" fill="{WINDSTORM}" stroke="{DEEP_OCEAN}" stroke-width="2.4"/>
        <circle cx="50" cy="34" r="2.4" fill="#fff" style="animation:kedip 1.4s ease-in-out infinite"/>
      </g>""",
    # kapsul obat berputar pelan
    "pil": f"""
      <g style="transform-origin:32px 32px;animation:putar 7s linear infinite">
        <g transform="rotate(-35 32 32)"><rect x="12" y="24" width="40" height="16" rx="8" fill="#fff" stroke="{DEEP_OCEAN}" stroke-width="2.4"/>
        <path d="M32 24h-12a8 8 0 0 0 0 16h12z" fill="{MERAH}" stroke="{DEEP_OCEAN}" stroke-width="2.4"/></g>
      </g>
      <path d="M52 10v6M49 13h6" stroke="{WINDSTORM}" stroke-width="2" stroke-linecap="round" style="animation:kedip 1.6s infinite"/>
      <path d="M12 50v5M9.5 52.5h5" stroke="{WINDSTORM}" stroke-width="2" stroke-linecap="round" style="animation:kedip 1.6s .8s infinite"/>""",
    # pembuluh darah dengan sel darah mengalir
    "sel": f"""
      <rect x="2" y="18" width="60" height="28" rx="14" fill="{MERAH_MUDA}"/>
      <g>
        <ellipse cx="0" cy="27" rx="6" ry="4" fill="{MERAH}" style="animation:alir 2.6s linear infinite"/>
        <ellipse cx="0" cy="38" rx="6" ry="4" fill="{MERAH}" style="animation:alir 2.6s linear .9s infinite"/>
        <ellipse cx="0" cy="31" rx="6" ry="4" fill="{MERAH}" style="animation:alir 2.6s linear 1.7s infinite"/>
        <circle cx="0" cy="34" r="3" fill="#fff" opacity=".8" style="animation:alir 3.4s linear .4s infinite"/>
      </g>""",
    # gelas air dengan gelembung
    "air": f"""
      <path d="M16 10h32l-4 46H20z" fill="#fff" stroke="{DEEP_OCEAN}" stroke-width="2.4" stroke-linejoin="round"/>
      <path d="M19 26h26l-3 30H22z" fill="{MELTING_ICE}" style="animation:ombak 2s ease-in-out infinite"/>
      <circle cx="28" cy="48" r="2" fill="#fff" style="animation:gelembung 2.2s ease-in infinite"/>
      <circle cx="36" cy="44" r="1.6" fill="#fff" style="animation:gelembung 2.2s ease-in .8s infinite"/>""",
    # bulan dan Z (tidur cukup)
    "tidur": f"""
      <path d="M38 12a20 20 0 1 0 14 30A16 16 0 0 1 38 12z" fill="{SUN_BEAM}" stroke="{DEEP_OCEAN}" stroke-width="2.4" stroke-linejoin="round"/>
      <text x="40" y="20" font-size="11" font-weight="700" fill="{WINDSTORM}" font-family="Manrope, sans-serif" style="animation:zzz 2.4s ease-out infinite">z</text>
      <text x="46" y="14" font-size="9" font-weight="700" fill="{WINDSTORM}" font-family="Manrope, sans-serif" style="animation:zzz 2.4s ease-out .8s infinite">z</text>""",
    # apel (makan sehat)
    "apel": f"""
      <g style="transform-origin:32px 58px;animation:ayun 3.2s ease-in-out infinite">
        <path d="M32 18c-6-5-20-4-20 12 0 14 10 26 20 22 10 4 20-8 20-22 0-16-14-17-20-12z" fill="{MERAH}"/>
        <path d="M32 18c0-5 2-9 5-11" stroke="{DEEP_OCEAN}" stroke-width="2.4" stroke-linecap="round"/>
        <path d="M34 12c4-5 10-5 12-3-3 4-8 5-12 3z" fill="{HIJAU}"/>
        <path d="M20 28a7 7 0 0 1 5-5" stroke="#fff" stroke-width="2.6" stroke-linecap="round" opacity=".7"/>
      </g>""",
    # sirene (darurat)
    "sirene": f"""
      <path d="M8 18l-5-3M56 18l5-3M32 6V0M14 8l-3-4M50 8l3-4" stroke="{MERAH}" stroke-width="2.6" stroke-linecap="round" style="animation:sirene .8s steps(1) infinite"/>
      <path d="M16 46V32a16 16 0 0 1 32 0v14z" fill="{MERAH}" style="animation:sirene .8s steps(1) infinite"/>
      <path d="M24 34a8 8 0 0 1 8-8" stroke="#fff" stroke-width="3" stroke-linecap="round" opacity=".8"/>
      <rect x="10" y="46" width="44" height="10" rx="4" fill="{DEEP_OCEAN}"/>""",
    # orang (pasien)
    "orang": f"""
      <circle cx="32" cy="32" r="28" fill="{AVALANCHE}" style="{_TENGAH}animation:riak 2.4s ease-out infinite"/>
      <circle cx="32" cy="22" r="9" fill="{DEEP_OCEAN}"/>
      <path d="M14 54a18 18 0 0 1 36 0z" fill="{DEEP_OCEAN}"/>
      <path d="M28 44h8M32 40v8" stroke="#fff" stroke-width="2.6" stroke-linecap="round"/>""",
    # papan grafik (data)
    "grafik": f"""
      <rect x="8" y="8" width="48" height="48" rx="10" fill="#fff" stroke="{DEEP_OCEAN}" stroke-width="2.4"/>
      <rect x="17" y="30" width="7" height="18" rx="2" fill="{MELTING_ICE}" style="transform-box:fill-box;transform-origin:bottom;animation:tumbuhY 1.6s ease-in-out infinite alternate"/>
      <rect x="28" y="22" width="7" height="26" rx="2" fill="{WINDSTORM}" style="transform-box:fill-box;transform-origin:bottom;animation:tumbuhY 1.6s ease-in-out .3s infinite alternate"/>
      <rect x="39" y="16" width="7" height="32" rx="2" fill="{DEEP_OCEAN}" style="transform-box:fill-box;transform-origin:bottom;animation:tumbuhY 1.6s ease-in-out .6s infinite alternate"/>""",
    # gedung rumah sakit
    "rs": f"""
      <rect x="10" y="20" width="44" height="36" rx="4" fill="#fff" stroke="{DEEP_OCEAN}" stroke-width="2.4"/>
      <rect x="22" y="8" width="20" height="16" rx="3" fill="{MERAH}" style="{_TENGAH}animation:denyut 1.6s ease-in-out infinite"/>
      <path d="M32 11v10M27 16h10" stroke="#fff" stroke-width="3" stroke-linecap="round"/>
      <rect x="16" y="28" width="7" height="6" rx="1.5" fill="{MELTING_ICE}" style="animation:kedip 2s ease-in-out infinite"/>
      <rect x="41" y="28" width="7" height="6" rx="1.5" fill="{MELTING_ICE}" style="animation:kedip 2s ease-in-out .6s infinite"/>
      <rect x="16" y="39" width="7" height="6" rx="1.5" fill="{MELTING_ICE}" style="animation:kedip 2s ease-in-out 1.2s infinite"/>
      <rect x="41" y="39" width="7" height="6" rx="1.5" fill="{MELTING_ICE}" style="animation:kedip 2s ease-in-out .3s infinite"/>
      <rect x="27" y="42" width="10" height="14" rx="2" fill="{WINDSTORM}"/>""",
    # perisai (perlindungan / model)
    "perisai": f"""
      <path d="M32 6l20 7v15c0 14-9 24-20 30C21 52 12 42 12 28V13z" fill="{AVALANCHE}" stroke="{DEEP_OCEAN}" stroke-width="2.4" stroke-linejoin="round"
            style="{_TENGAH}animation:denyut 2.4s ease-in-out infinite"/>
      <path d="M23 31l6 6 12-13" stroke="{DEEP_OCEAN}" stroke-width="3.4" stroke-linecap="round" stroke-linejoin="round"
            stroke-dasharray="70" style="animation:garisJalan 2s ease-in-out infinite alternate"/>""",
}


def ilustrasi(nama, ukuran=56, potong=False):
    """SVG ilustrasi kesehatan bergerak. potong=True menyembunyikan bagian di luar kotak."""
    luapan = "hidden" if potong or nama == "sel" else "visible"
    return (f'<svg width="{ukuran}" height="{ukuran}" viewBox="0 0 64 64" fill="none" '
            f'style="overflow:{luapan};flex:0 0 {ukuran}px;display:block">{" ".join(SVG_ILUSTRASI[nama].split())}</svg>')


# ---------------------------------------------------------------------
# 4. Tampilan global (CSS untuk elemen bawaan Streamlit)
# ---------------------------------------------------------------------
IKON_MENU = {
    1: '<path d="M3 11l9-8 9 8v10a1 1 0 0 1-1 1h-5v-7H9v7H4a1 1 0 0 1-1-1z"/>',
    2: '<path d="M3 3v18h18"/><path d="M7 15l4-4 3 3 5-6"/>',
    3: '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1.5"/>',
    4: '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
    5: '<path d="M3 21h18"/><path d="M5 21V7l7-4 7 4v14"/><path d="M12 8v6M9 11h6"/>',
    6: '<circle cx="12" cy="12" r="9"/><path d="M12 16v-5M12 8h.01"/>',
}


def ikon_css(n, warna):
    svg = (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='{warna}' "
           f"stroke-width='2' stroke-linecap='round' stroke-linejoin='round'>{IKON_MENU[n]}</svg>")
    return "url(\"data:image/svg+xml;utf8," + svg.replace("#", "%23").replace('"', "'") + "\")"


_RG = 'section[data-testid="stSidebar"] [role="radiogroup"]'
# Dua bentuk selektor: label langsung di dalam radiogroup, atau label yang dibungkus div (versi Streamlit baru)
ikon_menu_css = "".join(
    f'{_RG} > :nth-child({n}) label::before, {_RG} > label:nth-child({n})::before'
    f'{{background-image:{ikon_css(n, WINDSTORM)};}}'
    f'{_RG} > :nth-child({n}) label:has(input:checked)::before, {_RG} > label:nth-child({n}):has(input:checked)::before'
    f'{{background-image:{ikon_css(n, "#FFFFFF")};}}'
    for n in IKON_MENU)

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@500;600;700;800&family=Rubik:wght@400;500;600&display=swap');
{KEYFRAMES}
html, body, .stApp, .stMarkdown, .stText, p, label, input, textarea, button,
[data-testid="stWidgetLabel"], [data-baseweb="select"] div, .stDataFrame {{
    font-family: 'Rubik', sans-serif !important;
}}
h1, h2, h3, h4 {{ font-family: 'Manrope', sans-serif !important; color: {BLACK_PINE}; }}
.stApp {{ background: {LATAR}; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1420px; }}

/* ----- Sidebar ----- */
section[data-testid="stSidebar"] {{ background: #FFFFFF; border-right: 1px solid #E4EEF4; }}
section[data-testid="stSidebar"] .block-container {{ padding-top: 1rem; }}
section[data-testid="stSidebar"] [role="radiogroup"] {{ gap: 6px; display: flex; flex-direction: column; }}
section[data-testid="stSidebar"] [role="radiogroup"] label {{
    display: flex !important; align-items: center; gap: 12px; width: 100%;
    padding: 11px 14px; border-radius: 14px; margin: 0; cursor: pointer; transition: all .25s ease;
}}
section[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child:not(:has([data-testid="stMarkdownContainer"])) {{ display: none !important; }}
section[data-testid="stSidebar"] [role="radiogroup"] label input {{ position: absolute; opacity: 0; pointer-events: none; }}
section[data-testid="stSidebar"] [role="radiogroup"] label::before {{
    content: ""; width: 20px; height: 20px; flex: 0 0 20px; background-size: contain; background-repeat: no-repeat;
}}
section[data-testid="stSidebar"] [role="radiogroup"] label p {{ font-size: 15px; color: {ABU}; font-weight: 500; }}
section[data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background: {AVALANCHE}; transform: translateX(4px); }}
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{
    background: {DEEP_OCEAN}; box-shadow: 0 8px 18px rgba(27,61,89,.25);
}}
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {{ color: #FFFFFF; }}
{ikon_menu_css}

/* ----- Kartu putih (container dengan key berawalan "kartu") ----- */
div[class*="st-key-kartu"] {{
    background: #FFFFFF; border: 1px solid #E4EEF4; border-radius: 24px;
    padding: 20px 22px 14px 22px; box-shadow: 0 10px 30px rgba(27,61,89,.06);
    animation: muncul .7s ease both; transition: box-shadow .3s ease, transform .3s ease;
}}
div[class*="st-key-kartu"]:hover {{ box-shadow: 0 16px 36px rgba(27,61,89,.11); transform: translateY(-2px); }}

/* ----- Input ----- */
div[data-baseweb="select"] > div, div[data-baseweb="input"] > div, .stNumberInput input {{
    border-radius: 12px !important; background: #F4F9FC !important;
}}
.stButton > button, .stFormSubmitButton > button {{
    background: {DEEP_OCEAN}; color: #FFFFFF; border: none; border-radius: 14px;
    padding: 10px 26px; font-weight: 600; transition: transform .2s ease, box-shadow .2s ease;
}}
.stButton > button:hover, .stFormSubmitButton > button:hover {{
    color: #FFFFFF; background: {BLACK_PINE}; transform: translateY(-2px); box-shadow: 0 10px 20px rgba(27,61,89,.25);
}}
.kepala-kartu {{ display: flex; align-items: center; gap: 12px; margin-bottom: 4px; }}
.grid-saran {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 12px; margin: 6px 0 8px 0; }}
.kartu-saran {{ display: flex; gap: 14px; align-items: flex-start; background: #fff; border: 1px solid #E4EEF4; border-radius: 20px;
                padding: 14px 16px; box-shadow: 0 8px 22px rgba(27,61,89,.06); animation: muncul .6s ease both;
                transition: transform .25s ease, box-shadow .25s ease; }}
.kartu-saran:hover {{ transform: translateY(-3px); box-shadow: 0 14px 30px rgba(27,61,89,.11); }}
.chip-saran {{ display: inline-block; border-radius: 999px; padding: 3px 10px; font-size: 11.5px; font-weight: 600; color: {BLACK_PINE}; }}
.judul-saran {{ font-family: 'Manrope', sans-serif; font-weight: 700; font-size: 15px; color: {BLACK_PINE}; margin: 5px 0 2px 0; }}
.isi-saran {{ font-size: 13px; color: {ABU}; line-height: 1.5; }}
.kotak-darurat {{ display: flex; gap: 18px; align-items: center; flex-wrap: wrap; background: {MERAH_MUDA}; border: 2px solid {MERAH};
                  border-radius: 24px; padding: 18px 22px; margin-bottom: 16px; animation: muncul .5s ease both, darurat 1.6s ease-in-out infinite; }}
.kotak-darurat ul {{ margin: 6px 0 6px 18px; padding: 0; font-size: 13.5px; }}
.judul-kartu {{ font-family: 'Manrope', sans-serif !important; font-weight: 700; font-size: 18px !important; line-height: 1.3 !important; color: {BLACK_PINE}; margin: 0 !important; }}
.sub-kartu {{ font-size: 13px !important; line-height: 1.4 !important; color: {ABU}; margin: 2px 0 0 0 !important; }}
@media (prefers-reduced-motion: reduce) {{ *, *::before, *::after {{ animation: none !important; transition: none !important; }} }}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------
# 5. Komponen visual di dalam iframe (HTML + CSS + JavaScript)
# ---------------------------------------------------------------------
GAYA_KOMPONEN = f"""
<link href="https://fonts.googleapis.com/css2?family=Manrope:wght@500;600;700;800&family=Rubik:wght@400;500;600&display=swap" rel="stylesheet">
<style>
{KEYFRAMES}
* {{ box-sizing: border-box; }}
body {{ margin: 0; padding: 4px 6px 10px 6px; background: transparent; font-family: 'Rubik', sans-serif; color: {BLACK_PINE}; }}
.mn {{ font-family: 'Manrope', sans-serif; }}
.kartu {{ background: #FFFFFF; border: 1px solid #E4EEF4; border-radius: 24px; padding: 18px 20px;
          box-shadow: 0 10px 30px rgba(27,61,89,.06); animation: naik .7s cubic-bezier(.2,.8,.2,1) both;
          transition: transform .3s ease, box-shadow .3s ease; }}
.kartu:hover {{ transform: translateY(-4px); box-shadow: 0 16px 34px rgba(27,61,89,.12); }}
.chip {{ display: inline-flex; align-items: center; gap: 7px; padding: 7px 14px; border-radius: 999px; font-size: 13px; font-weight: 500; }}

/* tooltip, batang yang bisa diklik, panel info, tombol putar ulang */
#tt {{ position: fixed; z-index: 99; pointer-events: none; background: {BLACK_PINE}; color: #fff; font-size: 12.5px;
       line-height: 1.35; padding: 7px 10px; border-radius: 10px; max-width: 240px; opacity: 0; transition: opacity .15s ease;
       box-shadow: 0 8px 18px rgba(0,0,0,.18); }}
[data-tip], [data-info] {{ cursor: pointer; }}
.bisa-klik {{ transition: filter .2s ease, opacity .3s ease, transform .2s ease; }}
.bisa-klik:hover {{ filter: brightness(1.12) saturate(1.1); }}
.ada-aktif .bisa-klik:not(.aktif) {{ opacity: .35; }}
.info {{ margin-top: 10px; min-height: 40px; background: {AVALANCHE}; border-radius: 14px; padding: 9px 13px;
         font-size: 13px; color: {DEEP_OCEAN}; display: flex; gap: 10px; align-items: center; transition: background .3s ease; }}
.info.hidup {{ background: {SUN_BEAM}; animation: pudar .4s ease both; }}
.alat {{ display: flex; gap: 6px; justify-content: flex-end; align-items: center; margin-bottom: 6px; flex-wrap: wrap; }}
.tombol {{ border: 1px solid #DCE8F0; background: #fff; color: {DEEP_OCEAN}; border-radius: 999px; padding: 5px 12px;
           font: 500 12px 'Rubik', sans-serif; cursor: pointer; transition: all .2s ease; }}
.tombol:hover {{ background: {AVALANCHE}; }}
.tombol.pilih {{ background: {DEEP_OCEAN}; color: #fff; border-color: {DEEP_OCEAN}; }}
.batang-v {{ transition: height .8s cubic-bezier(.2,.8,.2,1); }}

/* kartu BE-FAST yang bisa dibalik */
.flip {{ perspective: 900px; cursor: pointer; }}
.flip-isi {{ position: relative; width: 100%; height: 100%; transition: transform .7s cubic-bezier(.2,.8,.2,1); transform-style: preserve-3d; }}
.flip:hover .flip-isi, .flip.balik .flip-isi {{ transform: rotateY(180deg); }}
.sisi {{ position: absolute; inset: 0; backface-visibility: hidden; border-radius: 20px; padding: 12px; display: flex;
         flex-direction: column; align-items: center; justify-content: center; text-align: center; }}
.sisi.belakang {{ transform: rotateY(180deg); background: {DEEP_OCEAN}; color: #fff; font-size: 12.5px; line-height: 1.35; }}
@media (prefers-reduced-motion: reduce) {{ *, *::before, *::after {{ animation: none !important; transition: none !important; }} }}
</style>
"""

# JavaScript: angka berjalan, tooltip, klik untuk info, putar ulang animasi, ganti mode grafik,
# donat interaktif, kartu yang bisa dibalik, dan detak jantung (bpm) yang berubah-ubah.
INTERAKSI_JS = """
<div id="tt"></div>
<script>
function fmtID(x, des) {
  var s = x.toFixed(des).split('.');
  s[0] = s[0].replace(/\\B(?=(\\d{3})+(?!\\d))/g, '.');
  return s.join(',');
}
function hitung(akar) {
  (akar || document).querySelectorAll('[data-hitung]').forEach(function (el) {
    var akhir = parseFloat(el.dataset.hitung), des = parseInt(el.dataset.des || '0'),
        depan = el.dataset.depan || '', belakang = el.dataset.belakang || '', mulai = null, lama = 1300;
    function langkah(t) {
      if (!mulai) mulai = t;
      var p = Math.min((t - mulai) / lama, 1), e = 1 - Math.pow(1 - p, 3);
      el.textContent = depan + fmtID(akhir * e, des) + belakang;
      if (p < 1) requestAnimationFrame(langkah);
    }
    requestAnimationFrame(langkah);
  });
}
hitung();

// tooltip mengikuti kursor
var tt = document.getElementById('tt');
document.addEventListener('mousemove', function (e) {
  var el = e.target.closest('[data-tip]');
  if (!el) { tt.style.opacity = 0; return; }
  tt.innerHTML = el.dataset.tip; tt.style.opacity = 1;
  var x = e.clientX + 14, y = e.clientY + 14;
  if (x + tt.offsetWidth > window.innerWidth - 4) x = e.clientX - tt.offsetWidth - 10;
  if (y + tt.offsetHeight > window.innerHeight - 4) y = e.clientY - tt.offsetHeight - 10;
  tt.style.left = x + 'px'; tt.style.top = y + 'px';
});
document.addEventListener('mouseleave', function () { tt.style.opacity = 0; });

// klik batang -> tampilkan keterangan di panel info, batang lain diredupkan
document.addEventListener('click', function (e) {
  var el = e.target.closest('[data-info]');
  if (el) {
    var grup = el.closest('[data-grup]'), aktif = el.classList.contains('aktif');
    grup.querySelectorAll('.aktif').forEach(function (a) { a.classList.remove('aktif'); });
    var panel = grup.querySelector('.info');
    if (aktif) { grup.classList.remove('ada-aktif'); if (panel) { panel.classList.remove('hidup'); panel.innerHTML = panel.dataset.awal; } return; }
    el.classList.add('aktif'); grup.classList.add('ada-aktif');
    if (panel) { panel.classList.remove('hidup'); void panel.offsetWidth; panel.classList.add('hidup'); panel.innerHTML = el.dataset.info; }
  }
  var f = e.target.closest('.flip'); if (f) f.classList.toggle('balik');
  // tombol putar ulang
  var p = e.target.closest('[data-putar]');
  if (p) {
    var akar = document.getElementById(p.dataset.putar);
    akar.querySelectorAll('*').forEach(function (x) {
      if (x.style && x.style.animation) { var a = x.style.animation; x.style.animation = 'none'; void x.offsetWidth; x.style.animation = a; }
    });
    hitung(akar);
  }
  // tombol ganti mode grafik (misalnya persentase <-> jumlah)
  var m = e.target.closest('[data-mode]');
  if (m) {
    var g = document.getElementById(m.dataset.target), mode = m.dataset.mode;
    m.parentNode.querySelectorAll('[data-mode]').forEach(function (b) { b.classList.toggle('pilih', b === m); });
    g.querySelectorAll('[data-h-' + mode + ']').forEach(function (b) { b.style.height = b.getAttribute('data-h-' + mode); });
    g.querySelectorAll('[data-t-' + mode + ']').forEach(function (b) { b.textContent = b.getAttribute('data-t-' + mode); });
    g.querySelectorAll('[data-tip-' + mode + ']').forEach(function (b) { b.dataset.tip = b.getAttribute('data-tip-' + mode); });
    g.querySelectorAll('[data-info-' + mode + ']').forEach(function (b) { b.dataset.info = b.getAttribute('data-info-' + mode); });
    g.querySelectorAll('[data-garis]').forEach(function (b) { b.style.display = mode === 'a' ? '' : 'none'; });
  }
});

// donat: arahkan kursor ke potongan -> teks di tengah berubah
document.querySelectorAll('[data-donat]').forEach(function (d) {
  var atas = d.querySelector('.d-atas'), bawah = d.querySelector('.d-bawah'), a0 = atas.textContent, b0 = bawah.textContent;
  d.querySelectorAll('circle[data-atas]').forEach(function (c) {
    c.addEventListener('mouseenter', function () { atas.textContent = c.dataset.atas; bawah.textContent = c.dataset.bawah; c.style.strokeWidth = parseFloat(c.getAttribute('stroke-width')) + 8; });
    c.addEventListener('mouseleave', function () { atas.textContent = a0; bawah.textContent = b0; c.style.strokeWidth = ''; });
  });
});

// detak jantung (bpm) di banner yang berubah sedikit setiap detik
document.querySelectorAll('[data-bpm]').forEach(function (el) {
  setInterval(function () { el.textContent = 68 + Math.round(Math.random() * 10); }, 1100);
});
</script>
"""


def tampilkan(isi_html, tinggi):
    components.html(f"<html><head>{GAYA_KOMPONEN}</head><body>{isi_html}{INTERAKSI_JS}</body></html>",
                    height=tinggi)


_nomor_id = [0]


def id_baru(awalan="g"):
    _nomor_id[0] += 1
    return f"{awalan}{_nomor_id[0]}"


IKON = {
    "users": '<path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M23 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/>',
    "heart": '<path d="M20.8 4.6a5.5 5.5 0 0 0-7.8 0L12 5.7l-1-1.1a5.5 5.5 0 0 0-7.8 7.8l1 1.1L12 21.2l7.8-7.7 1-1.1a5.5 5.5 0 0 0 0-7.8z"/>',
    "activity": '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
    "percent": '<line x1="19" y1="5" x2="5" y2="19"/><circle cx="6.5" cy="6.5" r="2.5"/><circle cx="17.5" cy="17.5" r="2.5"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "calendar": '<rect x="3" y="4" width="18" height="18" rx="3"/><path d="M16 2v4M8 2v4M3 10h18"/>',
    "bell": '<path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9"/><path d="M13.7 21a2 2 0 0 1-3.4 0"/>',
    "user": '<path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/>',
    "alert": '<path d="M10.3 3.9L1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/><path d="M12 9v4M12 17h.01"/>',
    "check": '<path d="M20 6L9 17l-5-5"/>',
    "layers": '<path d="M12 2l10 5-10 5L2 7z"/><path d="M2 17l10 5 10-5M2 12l10 5 10-5"/>',
    "replay": '<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/>',
    "phone": '<path d="M22 16.9v3a2 2 0 0 1-2.2 2 19.8 19.8 0 0 1-8.6-3.1 19.5 19.5 0 0 1-6-6A19.8 19.8 0 0 1 2.1 4.2 2 2 0 0 1 4.1 2h3a2 2 0 0 1 2 1.7c.1 1 .4 1.9.7 2.8a2 2 0 0 1-.5 2.1L8 9.9a16 16 0 0 0 6 6l1.3-1.3a2 2 0 0 1 2.1-.4c.9.3 1.8.6 2.8.7a2 2 0 0 1 1.7 2z"/>',
    "hospital": '<path d="M3 21h18"/><path d="M5 21V7l7-4 7 4v14"/><path d="M12 8v6M9 11h6"/><path d="M10 21v-4h4v4"/>',
    "pin": '<path d="M12 22s7-6.3 7-12a7 7 0 0 0-14 0c0 5.7 7 12 7 12z"/><circle cx="12" cy="10" r="2.5"/>',
    "route": '<circle cx="6" cy="19" r="2"/><circle cx="18" cy="5" r="2"/><path d="M8 19h7a3.5 3.5 0 0 0 0-7H9a3.5 3.5 0 0 1 0-7h7"/>',
    "toga": '<path d="M22 10L12 5 2 10l10 5 10-5z"/><path d="M6 12v5c3 2 9 2 12 0v-5"/><path d="M22 10v6"/>',
    "pointer": '<path d="M9 11V5a2 2 0 0 1 4 0v5M13 10V8a2 2 0 0 1 4 0v3M17 11a2 2 0 0 1 4 0v4a7 7 0 0 1-7 7h-1a7 7 0 0 1-6-3.4L4.3 14a2 2 0 0 1 3.4-2L9 14"/>',
}


def ikon(nama, warna="#FFFFFF", ukuran=22, tebal=2):
    return (f'<svg width="{ukuran}" height="{ukuran}" viewBox="0 0 24 24" fill="none" stroke="{warna}" '
            f'stroke-width="{tebal}" stroke-linecap="round" stroke-linejoin="round">{IKON[nama]}</svg>')


def bulat_ikon(nama, latar=DEEP_OCEAN, warna="#FFFFFF", d=46, ukuran=22, riak=False):
    """Ikon di dalam lingkaran. riak=True menambah gelombang denyut di belakangnya."""
    gelombang = (f'<span style="position:absolute;inset:0;border-radius:50%;background:{latar};'
                 f'animation:riak 2s ease-out infinite"></span>') if riak else ""
    return (f'<div style="position:relative;width:{d}px;height:{d}px;flex:0 0 {d}px">{gelombang}'
            f'<div style="position:relative;width:{d}px;height:{d}px;border-radius:50%;background:{latar};display:flex;'
            f'align-items:center;justify-content:center">{ikon(nama, warna, ukuran)}</div></div>')


def bingkai(isi, info_awal="Klik batang untuk melihat detail", tombol_tambahan="", putar=True):
    """Membungkus grafik: tombol putar ulang + panel info di bawahnya."""
    gid = id_baru()
    tombol = (f'<span class="tombol" data-putar="{gid}" data-tip="Putar ulang animasi grafik">'
              f'{ikon("replay", DEEP_OCEAN, 12)} putar ulang</span>') if putar else ""
    awal = f'{ikon("pointer", DEEP_OCEAN, 16)} {info_awal}'
    info = f'<div class="info" data-awal="{atr(awal)}">{awal}</div>' if info_awal else ""
    return (f'<div id="{gid}" data-grup="{gid}"><div class="alat">{tombol_tambahan.replace("__ID__", gid)}{tombol}</div>'
            f'{isi.replace("__ID__", gid)}{info}</div>')


def grafik_kolom(label, nilai, warna, format_nilai, tinggi_plot=200, garis=None, keterangan_garis="",
                 tip=None, info=None, nilai2=None, format2=None, tip2=None, info2=None, nama_mode=("Persentase", "Jumlah")):
    """Grafik batang tegak yang interaktif.
    - tip / info  : teks tooltip dan keterangan saat batang diklik
    - nilai2 dst. : data kedua; muncul tombol untuk berganti tampilan (batang bergerak ke tinggi baru)"""
    maks = max(max(nilai), garis or 0) * 1.12 or 1
    maks2 = (max(nilai2) * 1.12 or 1) if nilai2 is not None else 1
    kolom = ""
    for i, (l, v, w) in enumerate(zip(label, nilai, warna)):
        t = v / maks * 100
        atribut = ""
        if nilai2 is not None:
            t2 = nilai2[i] / maks2 * 100
            atribut = f'data-h-a="{t:.1f}%" data-h-b="{t2:.1f}%"'
        atr_teks = f'data-t-a="{format_nilai(v)}" data-t-b="{format2(nilai2[i])}"' if nilai2 is not None else ""
        atr_tip = f'data-tip-a="{atr(tip[i])}" data-tip-b="{atr(tip2[i])}"' if (tip2 and tip) else ""
        atr_info = f'data-info-a="{atr(info[i])}" data-info-b="{atr(info2[i])}"' if (info2 and info) else ""
        kolom += f"""
        <div style="flex:1;display:flex;flex-direction:column;align-items:center;min-width:0">
          <div style="height:{tinggi_plot}px;width:100%;display:flex;flex-direction:column;justify-content:flex-end;align-items:center">
            <div class="mn" {atr_teks} style="font-weight:700;font-size:13px;margin-bottom:6px;white-space:nowrap;
                 animation:pudar .5s ease {0.6 + i * .08:.2f}s both">{format_nilai(v)}</div>
            <div class="bisa-klik batang-v" {atribut} {atr_tip} {atr_info}
                 data-tip="{atr(tip[i]) if tip else ''}" {f'data-info="{atr(info[i])}"' if info else ''}
                 style="width:62%;max-width:56px;height:{t:.1f}%;background:{w};border-radius:12px 12px 6px 6px;
                 transform-origin:bottom;animation:tumbuhY 1.1s cubic-bezier(.2,.8,.2,1) {i * .08:.2f}s both"></div>
          </div>
          <div style="margin-top:8px;font-size:12.5px;color:{ABU};text-align:center;line-height:1.2">{l}</div>
        </div>"""
    garis_html = ""
    if garis:
        posisi = garis / maks * tinggi_plot
        garis_html = (f'<div data-garis style="position:absolute;left:0;right:0;bottom:{posisi:.0f}px;border-top:2px dashed {WINDSTORM};'
                      f'animation:pudar .6s ease 1s both"><span style="position:absolute;left:0;top:-22px;font-size:11.5px;'
                      f'color:{WINDSTORM};background:#fff;padding:0 4px">{keterangan_garis}</span></div>')
    tombol = ""
    if nilai2 is not None:
        tombol = (f'<span class="tombol pilih" data-mode="a" data-target="__ID__">{nama_mode[0]}</span>'
                  f'<span class="tombol" data-mode="b" data-target="__ID__">{nama_mode[1]}</span>')
    grafik = f"""
    <div style="position:relative">
      <div style="position:absolute;left:0;right:0;top:0;height:{tinggi_plot}px;pointer-events:none">{garis_html}</div>
      <div style="display:flex;gap:6px;align-items:stretch">{kolom}</div>
    </div>"""
    return grafik, tombol


def grafik_batang(baris, maks=None, lebar_label=150, lebar_nilai=64):
    """Grafik batang mendatar. baris = list of dict(label, nilai, warna, teks, sd, sub, tip, info)."""
    maks = maks or max(b["nilai"] + b.get("sd", 0) for b in baris) * 1.05 or 1
    isi = ""
    for i, b in enumerate(baris):
        p = b["nilai"] / maks * 100
        sd = ""
        if b.get("sd"):
            kiri, kanan = (b["nilai"] - b["sd"]) / maks * 100, (b["nilai"] + b["sd"]) / maks * 100
            sd = (f'<div style="position:absolute;left:{kiri:.1f}%;width:{kanan - kiri:.1f}%;top:50%;height:0;'
                  f'border-top:2px solid {BLACK_PINE};animation:pudar .4s ease {0.9 + i * .08:.2f}s both;pointer-events:none">'
                  f'<span style="position:absolute;left:0;top:-6px;height:10px;border-left:2px solid {BLACK_PINE}"></span>'
                  f'<span style="position:absolute;right:0;top:-6px;height:10px;border-left:2px solid {BLACK_PINE}"></span></div>')
        sub = f'<div style="font-size:11.5px;color:{ABU}">{b["sub"]}</div>' if b.get("sub") else ""
        tip = f'data-tip="{atr(b["tip"])}"' if b.get("tip") else ""
        info = f'data-info="{atr(b["info"])}"' if b.get("info") else ""
        isi += f"""
        <div style="display:grid;grid-template-columns:{lebar_label}px 1fr {lebar_nilai}px;align-items:center;gap:12px;margin:9px 0">
          <div style="font-size:13.5px;text-align:right;line-height:1.2">{b["label"]}{sub}</div>
          <div style="position:relative;height:22px;background:#F1F6FA;border-radius:999px">
            <div class="bisa-klik" {tip} {info} style="height:100%;width:{p:.1f}%;background:{b["warna"]};border-radius:999px;transform-origin:left;
                 animation:tumbuhX 1.1s cubic-bezier(.2,.8,.2,1) {i * .08:.2f}s both"></div>{sd}
          </div>
          <div class="mn" style="font-weight:700;font-size:14px;animation:pudar .5s ease {0.6 + i * .08:.2f}s both">{b["teks"]}</div>
        </div>"""
    return isi


def donat(bagian, tengah_atas, tengah_bawah, d=190, tebal=26):
    """Donat interaktif: arahkan kursor ke potongan untuk melihat angkanya."""
    r = (d - tebal) / 2
    keliling = 2 * np.pi * r
    total = sum(v for _, v, _ in bagian)
    lingkar, awal = "", 0
    for i, (nama, v, w) in enumerate(bagian):
        panjang = v / total * keliling
        lingkar += (f'<circle cx="{d / 2}" cy="{d / 2}" r="{r:.1f}" fill="none" stroke="{w}" stroke-width="{tebal}" '
                    f'stroke-dasharray="{panjang:.1f} {keliling:.1f}" stroke-dashoffset="{-awal:.1f}" '
                    f'transform="rotate(-90 {d / 2} {d / 2})" data-atas="{angka_id(v / total * 100, 1)}%" '
                    f'data-bawah="{nama} · {angka_id(v)} pasien" data-tip="{nama}: {angka_id(v)} pasien" '
                    f'style="cursor:pointer;transition:stroke-width .25s ease;animation:pudar .3s ease {i * .5:.1f}s both"/>')
        awal += panjang
    return f"""
    <div data-donat style="position:relative;width:{d}px;height:{d}px;margin:0 auto;animation:naik .8s ease both">
      <svg width="{d}" height="{d}" style="overflow:visible"><circle cx="{d / 2}" cy="{d / 2}" r="{r:.1f}" fill="none" stroke="#F1F6FA" stroke-width="{tebal}"/>{lingkar}</svg>
      <div style="position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;pointer-events:none">
        <div style="animation:denyut 1.4s ease-in-out infinite;margin-bottom:2px">{ilustrasi("jantung", 30)}</div>
        <div class="mn d-atas" style="font-weight:800;font-size:26px">{tengah_atas}</div>
        <div class="d-bawah" style="font-size:12px;color:{ABU};max-width:120px;text-align:center">{tengah_bawah}</div>
      </div>
    </div>"""


def meteran(nilai, batas=None, teks_atas="", teks_bawah="", warna=DEEP_OCEAN, lebar=300):
    """Meteran setengah lingkaran. nilai dan batas dalam rentang 0-1."""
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
                 f'font-family="Rubik, sans-serif" style="animation:pudar .5s ease 1.3s both">batas {angka_id(batas * 100, 1)}%</text>')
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
        {busur}{tanda}
      </svg>
      <div style="position:absolute;left:0;right:0;bottom:6px;text-align:center">
        <div class="mn" style="font-weight:800;font-size:clamp(28px,9vw,40px);line-height:1">{teks_atas}</div>
        <div style="font-size:11.5px;line-height:1.25;color:{ABU};margin:4px auto 0 auto;max-width:62%">{teks_bawah}</div>
      </div>
    </div>"""


def kartu_kpi(daftar):
    """daftar = list of (ilustrasi, judul, angka, desimal, belakang, keterangan, tooltip)."""
    isi = ""
    for i, (gambar, judul, nilai, des, belakang, ket, tip) in enumerate(daftar):
        isi += f"""
        <div class="kartu" data-tip="{tip}" style="flex:1;min-width:0;display:flex;flex-direction:column;gap:10px;animation-delay:{i * .1:.1f}s">
          <div style="display:flex;justify-content:space-between;align-items:flex-start">
            {ilustrasi(gambar, 50)}
            <span style="font-size:12px;color:{ABU};text-align:right;max-width:55%">{ket}</span>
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


def judul_kartu(judul, sub="", gambar=None):
    """Judul kartu, opsional dengan ilustrasi kesehatan bergerak di kiri."""
    kiri = ilustrasi(gambar, 40) if gambar else ""
    teks = f'<p class="judul-kartu">{judul}</p>' + (f'<p class="sub-kartu">{sub}</p>' if sub else "")
    st.markdown(f'<div class="kepala-kartu">{kiri}<div>{teks}</div></div>', unsafe_allow_html=True)


def kepala_halaman(judul, sub, chip_kiri, gambar=("otak", "jantung")):
    """Bagian atas setiap halaman: judul, chip, dan banner kesehatan beranimasi."""
    hari = date.today()
    bulan = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"][hari.month - 1]
    ekg = ("M0 60 L120 60 L135 60 L145 30 L155 90 L165 15 L178 100 L190 60 L260 60 L275 48 L290 60 "
           "L400 60 L415 60 L425 30 L435 90 L445 15 L458 100 L470 60 L540 60 L555 48 L570 60 L700 60")
    sel_darah = "".join(
        f'<span style="position:absolute;top:{t}px;left:-30px;width:{w}px;height:{w * .62:.0f}px;border-radius:50%;'
        f'background:rgba(248,211,214,.55);animation:aliran {d}s linear {dl}s infinite"></span>'
        for t, w, d, dl in [(14, 22, 9, 0), (70, 16, 7, 2), (40, 26, 11, 4), (88, 18, 8, 1), (24, 14, 6.5, 3.4)])
    tampilkan(f"""
    <style>
      @media (max-width:1020px) {{ .sembunyi {{ display:none !important; }} }}
      @keyframes aliran {{ from {{ transform: translateX(0); }} to {{ transform: translateX(1500px); }} }}
    </style>
    <div style="display:flex;gap:10px;justify-content:space-between;align-items:center;margin-bottom:14px;animation:naik .6s ease both">
      <div>
        <span class="chip" style="background:{AVALANCHE};color:{DEEP_OCEAN};padding:4px 12px;font-size:12.5px;font-weight:600;margin-bottom:6px">
          {ikon("toga", DEEP_OCEAN, 15)}Final Project DMV · Kelompok 4</span>
        <div class="mn" style="font-weight:800;font-size:34px;line-height:1.1">{judul}</div>
        <div style="font-size:14px;color:{ABU};margin-top:4px">{sub}</div>
      </div>
      <div style="display:flex;align-items:center;gap:10px">
        <span class="chip sembunyi" style="background:{SUN_BEAM};color:{DEEP_OCEAN}">{ikon("layers", DEEP_OCEAN, 16)}{chip_kiri}</span>
        <span class="chip" style="background:{DEEP_OCEAN};color:#fff">{ikon("calendar", "#fff", 16)}{hari.day} {bulan} {hari.year}</span>
        <span class="chip sembunyi" style="background:#fff;border:1px solid #E4EEF4;color:{MERAH}" data-tip="Ilustrasi detak jantung (bukan data asli)">
          <span style="display:inline-block;animation:denyut 1.1s ease-in-out infinite">{ikon("heart", MERAH, 16)}</span>
          <b class="mn" data-bpm>72</b>&nbsp;bpm</span>
      </div>
    </div>
    <div style="position:relative;overflow:hidden;border-radius:24px;height:124px;
         background:linear-gradient(120deg,{DEEP_OCEAN},{WINDSTORM},{DEEP_OCEAN});background-size:220% 220%;
         animation:geser 9s ease infinite, naik .7s ease both">
      {sel_darah}
      <svg viewBox="0 0 700 120" preserveAspectRatio="none" style="position:absolute;top:0;bottom:0;right:0;left:60%;width:40%;height:100%;opacity:.5">
        <path d="{ekg}" fill="none" stroke="{AVALANCHE}" stroke-width="3" stroke-linejoin="round"
              stroke-dasharray="1000" style="animation:ekg 3.2s linear infinite"/>
      </svg>
      <div style="position:absolute;left:24px;top:0;bottom:0;display:flex;align-items:center;gap:16px">
        <div style="width:76px;height:76px;border-radius:22px;background:rgba(255,255,255,.92);display:flex;align-items:center;justify-content:center">
          {ilustrasi(gambar[0], 56)}</div>
        <div style="color:#fff">
          <div class="mn" style="font-weight:800;font-size:22px">Kenali risiko stroke lebih awal</div>
          <div style="font-size:13.5px;opacity:.88;margin-top:3px">Analisis data 5.109 pasien dengan Regresi Logistik dan Random Forest</div>
        </div>
      </div>
      <div class="sembunyi" style="position:absolute;right:26px;top:18px;width:86px;height:86px;border-radius:50%;
           background:rgba(255,255,255,.92);display:flex;align-items:center;justify-content:center">{ilustrasi(gambar[1], 60)}</div>
    </div>""", 262)


def fakta_befast(tinggi_kartu=150):
    """Kartu BE-FAST yang bisa dibalik (arahkan kursor atau klik)."""
    isi = [
        ("B", "Balance", "Keseimbangan", "Tiba-tiba sempoyongan, pusing berputar, atau kesulitan berjalan.", "otak"),
        ("E", "Eyes", "Mata", "Penglihatan tiba-tiba kabur, berbayang, atau hilang pada salah satu maupun kedua mata.", "kaca"),
        ("F", "Face", "Wajah", "Wajah tampak tidak simetris, salah satu sisinya terlihat turun saat tersenyum.", "wajah"),
        ("A", "Arm", "Lengan", "Lengan atau tungkai pada satu sisi tubuh tiba-tiba terasa lemah atau mati rasa.", "lengan"),
        ("S", "Speech", "Bicara", "Bicara tiba-tiba pelo, sulit dipahami, atau kesulitan menemukan kata.", "bicara"),
        ("T", "Time", "Waktu", "Segera bawa ke IGD terdekat dan catat waktu pertama kali gejala muncul.", "sirene"),
    ]
    gambar_kecil = {
        "kaca": f'<svg width="44" height="44" viewBox="0 0 64 64" fill="none"><path d="M6 32s10-16 26-16 26 16 26 16-10 16-26 16S6 32 6 32z" stroke="{DEEP_OCEAN}" stroke-width="3"/>'
                f'<circle cx="32" cy="32" r="8" fill="{WINDSTORM}" style="transform-box:fill-box;transform-origin:center;animation:denyut 2s infinite"/></svg>',
        "wajah": f'<svg width="44" height="44" viewBox="0 0 64 64" fill="none"><circle cx="32" cy="32" r="24" fill="{SUN_BEAM}" stroke="{DEEP_OCEAN}" stroke-width="3"/>'
                 f'<circle cx="24" cy="27" r="3" fill="{DEEP_OCEAN}"/><circle cx="40" cy="27" r="3" fill="{DEEP_OCEAN}"/>'
                 f'<path d="M22 40c5 3 12 2 18-4" stroke="{MERAH}" stroke-width="3" stroke-linecap="round" style="animation:kedip 2s infinite"/></svg>',
        "lengan": f'<svg width="44" height="44" viewBox="0 0 64 64" fill="none"><circle cx="32" cy="14" r="7" fill="{DEEP_OCEAN}"/>'
                  f'<path d="M32 22v20M32 42l-8 14M32 42l8 14" stroke="{DEEP_OCEAN}" stroke-width="4" stroke-linecap="round"/>'
                  f'<path d="M32 28l-14-4" stroke="{DEEP_OCEAN}" stroke-width="4" stroke-linecap="round"/>'
                  f'<path d="M32 28l14 6" stroke="{MERAH}" stroke-width="4" stroke-linecap="round" style="transform-origin:32px 28px;animation:ayun 2s ease-in-out infinite"/></svg>',
        "bicara": f'<svg width="44" height="44" viewBox="0 0 64 64" fill="none"><path d="M10 14h44v28H30l-12 10v-10h-8z" fill="{AVALANCHE}" stroke="{DEEP_OCEAN}" stroke-width="3" stroke-linejoin="round"/>'
                  f'<circle cx="22" cy="28" r="3" fill="{DEEP_OCEAN}" style="animation:kedip 1.2s infinite"/><circle cx="32" cy="28" r="3" fill="{DEEP_OCEAN}" style="animation:kedip 1.2s .3s infinite"/>'
                  f'<circle cx="42" cy="28" r="3" fill="{DEEP_OCEAN}" style="animation:kedip 1.2s .6s infinite"/></svg>',
    }
    kotak = ""
    for i, (huruf, inggris, indo, arti, gb) in enumerate(isi):
        gambar = gambar_kecil.get(gb) or ilustrasi(gb, 44)
        warna_huruf = MERAH if huruf == "T" else DEEP_OCEAN
        kotak += f"""
        <div class="flip" style="flex:1;min-width:0;height:{tinggi_kartu}px;animation:naik .6s ease {i * .08:.2f}s both">
          <div class="flip-isi">
            <div class="sisi" style="background:{AVALANCHE if huruf != 'T' else MERAH_MUDA}">
              {gambar}
              <div class="mn" style="font-weight:800;font-size:28px;color:{warna_huruf};line-height:1;margin-top:6px">{huruf}</div>
              <div style="font-size:12.5px;font-weight:600">{indo}</div>
              <div style="font-size:11px;color:{ABU}">{inggris}</div>
            </div>
            <div class="sisi belakang" style="background:{DEEP_OCEAN if huruf != 'T' else MERAH}">{arti}</div>
          </div>
        </div>"""
    return f'<div style="display:flex;gap:10px">{kotak}</div>'


def pencari_rs(tinggi_peta=430):
    """Pencari rumah sakit terdekat.
    - "Gunakan lokasi saya": memakai lokasi dari browser (dengan izin pengguna, tidak disimpan).
    - Atau ketik nama kota/kecamatan.
    Daftar rumah sakit diambil dari OpenStreetMap (Overpass API), peta dari Google Maps."""
    gaya = f"""
    <style>
      .rs-alat {{ display:flex; gap:8px; flex-wrap:wrap; align-items:center; margin-bottom:10px; }}
      .rs-tombol {{ display:inline-flex; align-items:center; gap:7px; border:none; border-radius:12px; padding:10px 16px;
                    background:{DEEP_OCEAN}; color:#fff; font:600 13.5px 'Rubik',sans-serif; cursor:pointer; transition:all .2s; }}
      .rs-tombol:hover {{ background:{BLACK_PINE}; transform:translateY(-2px); }}
      .rs-tombol.sekunder {{ background:{AVALANCHE}; color:{DEEP_OCEAN}; }}
      .rs-input {{ flex:1; min-width:180px; border:1px solid #DCE8F0; background:#F4F9FC; border-radius:12px; padding:10px 12px;
                   font:14px 'Rubik',sans-serif; outline:none; }}
      .rs-input:focus {{ border-color:{WINDSTORM}; }}
      .rs-pilih {{ border:1px solid #DCE8F0; background:#fff; border-radius:12px; padding:9px 10px; font:13px 'Rubik',sans-serif; }}
      .rs-status {{ font-size:13px; color:{ABU}; margin:2px 0 10px 0; display:flex; gap:8px; align-items:center; min-height:20px; }}
      .rs-putar {{ width:16px; height:16px; border:2.5px solid {MELTING_ICE}; border-top-color:{DEEP_OCEAN}; border-radius:50%;
                   animation:putar .8s linear infinite; display:none; }}
      .rs-isi {{ display:grid; grid-template-columns:minmax(260px,1fr) 1.4fr; gap:14px; }}
      .rs-daftar {{ max-height:{tinggi_peta}px; overflow-y:auto; padding-right:4px; display:flex; flex-direction:column; gap:8px; }}
      .rs-item {{ border:1px solid #E4EEF4; border-radius:16px; padding:11px 13px; background:#fff; cursor:pointer;
                  transition:all .2s; animation:naik .4s ease both; }}
      .rs-item:hover, .rs-item.aktif {{ border-color:{WINDSTORM}; box-shadow:0 8px 18px rgba(27,61,89,.10); }}
      .rs-nama {{ font:700 14px 'Manrope',sans-serif; color:{BLACK_PINE}; }}
      .rs-ket {{ font-size:12px; color:{ABU}; margin-top:2px; line-height:1.35; }}
      .rs-lencana {{ display:inline-block; border-radius:999px; padding:2px 9px; font-size:11px; font-weight:600; margin:5px 4px 0 0; }}
      .rs-aksi {{ display:flex; gap:6px; margin-top:8px; flex-wrap:wrap; }}
      .rs-aksi a {{ display:inline-flex; align-items:center; gap:5px; text-decoration:none; font-size:12px; font-weight:600;
                    border-radius:999px; padding:5px 11px; background:{AVALANCHE}; color:{DEEP_OCEAN}; }}
      .rs-aksi a.utama {{ background:{DEEP_OCEAN}; color:#fff; }}
      .rs-peta {{ width:100%; height:{tinggi_peta}px; border:0; border-radius:18px; background:{AVALANCHE}; }}
      .rs-saran {{ font-size:12.5px; color:{ABU}; margin:-4px 0 10px 0; display:flex; gap:6px; flex-wrap:wrap; align-items:center; }}
      .rs-chip {{ background:{AVALANCHE}; color:{DEEP_OCEAN}; border-radius:999px; padding:4px 11px; cursor:pointer; font-weight:600; transition:all .2s; }}
      .rs-chip:hover {{ background:{DEEP_OCEAN}; color:#fff; }}
      .rs-kosong a {{ color:{DEEP_OCEAN}; font-weight:600; }}
      .rs-kosong {{ text-align:center; color:{ABU}; font-size:13px; padding:26px 10px; background:{LATAR}; border-radius:16px; }}
      @media (max-width:760px) {{ .rs-isi {{ grid-template-columns:1fr; }} .rs-daftar {{ max-height:260px; }} }}
    </style>"""
    tubuh = f"""
    <div class="rs-alat">
      <button class="rs-tombol" id="rs-lokasi">{ikon("pin", "#fff", 16)} Gunakan lokasi saya</button>
      <input class="rs-input" id="rs-kota" placeholder="Atau ketik nama kota/kecamatan, misalnya Lowokwaru, Malang">
      <button class="rs-tombol sekunder" id="rs-cari">Cari</button>
      <select class="rs-pilih" id="rs-jarak" title="Jarak pencarian">
        <option value="5000">Radius 5 km</option><option value="10000" selected>Radius 10 km</option><option value="20000">Radius 20 km</option>
      </select>
    </div>
    <div class="rs-status"><span class="rs-putar" id="rs-putar"></span><span id="rs-pesan">Tekan <b>Gunakan lokasi saya</b> atau ketik nama
      daerah Anda untuk menampilkan rumah sakit terdekat.</span></div>
    <div class="rs-saran" id="rs-saran"></div>
    <div class="rs-isi">
      <div class="rs-daftar" id="rs-daftar">
        <div class="rs-kosong"><div style="display:flex;justify-content:center;margin-bottom:6px">{ilustrasi("rs", 70)}</div>
          Daftar rumah sakit akan muncul di sini, diurutkan dari yang paling dekat.</div>
      </div>
      <iframe class="rs-peta" id="rs-peta" loading="lazy" referrerpolicy="no-referrer-when-downgrade"
              src="https://maps.google.com/maps?q=rumah%20sakit%20Indonesia&z=5&output=embed"></iframe>
    </div>
    <div style="font-size:11.5px;color:{ABU};margin-top:10px;line-height:1.4">Lokasi hanya digunakan di browser Anda dan tidak disimpan.
      Data rumah sakit bersumber dari OpenStreetMap, sehingga sebaiknya konfirmasi layanan IGD melalui telepon sebelum berangkat.</div>
    """
    skrip = """
    <script>
    (function () {
      var $ = function (id) { return document.getElementById(id); };
      // Beberapa server cadangan: jika satu sibuk/menolak, server berikutnya dicoba.
      var SERVER_RS = ['https://overpass-api.de/api/interpreter',
                       'https://overpass.private.coffee/api/interpreter',
                       'https://maps.mail.ru/osm/tools/overpass/api/interpreter',
                       'https://overpass.kumi.systems/api/interpreter'];
      var RADIUS_CADANGAN = [25000, 50000];
      var nomorCari = 0;   // mencegah hasil pencarian lama menimpa pencarian baru

      function status(teks, sibuk) { $('rs-pesan').innerHTML = teks; $('rs-putar').style.display = sibuk ? 'inline-block' : 'none'; }
      function km(m) { return (m / 1000).toFixed(1).replace('.', ',') + ' km'; }
      function aman(t) { return String(t || '').replace(/[&<>"]/g, function (c) { return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]; }); }
      function jarak(a, b, c, d) {
        var R = 6371000, r = Math.PI / 180, dLat = (c - a) * r, dLon = (d - b) * r;
        var x = Math.sin(dLat / 2) * Math.sin(dLat / 2) + Math.cos(a * r) * Math.cos(c * r) * Math.sin(dLon / 2) * Math.sin(dLon / 2);
        return 2 * R * Math.asin(Math.sqrt(x));
      }
      function peta(q, z) { $('rs-peta').src = 'https://maps.google.com/maps?q=' + encodeURIComponent(q) + '&z=' + z + '&output=embed'; }
      function linkGoogle(q) { return 'https://www.google.com/maps/search/' + encodeURIComponent(q); }
      function kosongkan(pesanHtml) { $('rs-daftar').innerHTML = '<div class="rs-kosong">' + pesanHtml + '</div>'; }

      // fetch dengan batas waktu (detik)
      function ambil(url, opsi, detik) {
        var ctl = new AbortController(), t = setTimeout(function () { ctl.abort(); }, (detik || 15) * 1000);
        opsi = opsi || {}; opsi.signal = ctl.signal;
        return fetch(url, opsi).then(function (r) { clearTimeout(t); if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); },
                                     function (e) { clearTimeout(t); throw e; });
      }

      // ---------- 1) nama daerah -> koordinat (3 layanan cadangan) ----------
      function dariOpenMeteo(k) {
        return ambil('https://geocoding-api.open-meteo.com/v1/search?count=6&language=id&format=json&countryCode=ID&name=' + encodeURIComponent(k), {}, 10)
          .then(function (d) {
            return (d.results || []).map(function (x) {
              return { nama: x.name, ket: [x.admin3, x.admin2, x.admin1].filter(Boolean).join(', '), lat: x.latitude, lon: x.longitude };
            });
          });
      }
      function dariPhoton(k) {
        return ambil('https://photon.komoot.io/api/?limit=6&bbox=94.5,-11.5,141.5,6.5&q=' + encodeURIComponent(k), {}, 10)
          .then(function (d) {
            return (d.features || []).filter(function (f) { return !f.properties.countrycode || f.properties.countrycode === 'ID'; })
              .map(function (f) {
                var p = f.properties;
                return { nama: p.name, ket: [p.district || p.city, p.county, p.state].filter(Boolean).join(', '),
                         lat: f.geometry.coordinates[1], lon: f.geometry.coordinates[0] };
              });
          });
      }
      function dariNominatim(k) {
        return ambil('https://nominatim.openstreetmap.org/search?format=json&limit=6&countrycodes=id&accept-language=id&q=' + encodeURIComponent(k), {}, 10)
          .then(function (h) {
            return h.map(function (x) {
              var bagian = String(x.display_name || '').split(',');
              return { nama: bagian[0], ket: bagian.slice(1, 4).join(',').trim(), lat: parseFloat(x.lat), lon: parseFloat(x.lon) };
            });
          });
      }
      function cariKoordinat(k) {
        var layanan = [dariOpenMeteo, dariPhoton, dariNominatim];
        function coba(i) {
          if (i >= layanan.length) return Promise.resolve([]);
          return layanan[i](k).then(function (h) { return h.length ? h : coba(i + 1); }, function () { return coba(i + 1); });
        }
        return coba(0);
      }

      // ---------- 2) koordinat -> daftar rumah sakit (beberapa server cadangan) ----------
      function tanyaRS(q, i) {
        i = i || 0;
        return ambil(SERVER_RS[i], { method: 'POST', body: 'data=' + encodeURIComponent(q),
                                     headers: { 'Content-Type': 'application/x-www-form-urlencoded' } }, 20)
          .catch(function (e) { if (i + 1 < SERVER_RS.length) return tanyaRS(q, i + 1); throw e; });
      }
      function ambilRS(lat, lon, r) {
        var q = '[out:json][timeout:25];(nwr["amenity"="hospital"](around:' + r + ',' + lat + ',' + lon + ');' +
                'nwr["healthcare"="hospital"](around:' + r + ',' + lat + ',' + lon + '););out center 120;';
        return tanyaRS(q).then(function (d) {
          var sudah = {};
          return (d.elements || []).map(function (e) {
            var la = e.lat || (e.center && e.center.lat), lo = e.lon || (e.center && e.center.lon), t = e.tags || {};
            return { id: e.type + e.id, nama: t.name || t['name:id'] || 'Rumah sakit (nama belum tercatat)', lat: la, lon: lo,
                     jarak: jarak(lat, lon, la, lo), igd: t.emergency === 'yes', telp: t.phone || t['contact:phone'] || '',
                     alamat: [t['addr:street'], t['addr:city'] || t['addr:district'] || t['addr:subdistrict']].filter(Boolean).join(', ') };
          }).filter(function (x) { if (!x.lat || !x.lon || sudah[x.id]) return false; sudah[x.id] = 1; return true; })
            .sort(function (a, b) { return a.jarak - b.jarak; }).slice(0, 15);
        });
      }

      function tampilkanDaftar(rs, daerah, r) {
        status('Ditemukan <b>' + rs.length + '</b> rumah sakit terdekat dari ' + daerah + ' (radius ' + (r / 1000) +
               ' km). Klik nama rumah sakit untuk melihatnya di peta.', false);
        $('rs-daftar').innerHTML = rs.map(function (x, i) {
          var rute = 'https://www.google.com/maps/dir/?api=1&destination=' + x.lat + ',' + x.lon;
          return '<div class="rs-item" data-i="' + i + '" style="animation-delay:' + (i * 0.04) + 's">' +
            '<div style="display:flex;justify-content:space-between;gap:8px"><div class="rs-nama">' + (i + 1) + '. ' + aman(x.nama) + '</div>' +
            '<div style="font:700 13px Manrope,sans-serif;color:#1B3D59;white-space:nowrap">' + km(x.jarak) + '</div></div>' +
            (x.alamat ? '<div class="rs-ket">' + aman(x.alamat) + '</div>' : '') +
            (x.igd ? '<span class="rs-lencana" style="background:#F8D3D6;color:#B33E48">Tersedia IGD</span>' : '') +
            '<div class="rs-aksi"><a class="utama" href="' + rute + '" target="_blank" rel="noopener">Petunjuk arah</a>' +
            (x.telp ? '<a href="tel:' + aman(x.telp.split(';')[0].replace(/\\s/g, '')) + '">Telepon</a>' : '') + '</div></div>';
        }).join('');
        document.querySelectorAll('.rs-item').forEach(function (el) {
          el.addEventListener('click', function (ev) {
            if (ev.target.closest('a')) return;
            document.querySelectorAll('.rs-item.aktif').forEach(function (a) { a.classList.remove('aktif'); });
            el.classList.add('aktif');
            var x = rs[+el.dataset.i];
            peta(x.nama + ' @' + x.lat + ',' + x.lon, 16);
          });
        });
      }

      // cari rumah sakit; jika kosong, radius diperluas otomatis (25 km lalu 50 km)
      function tampilkan(lat, lon, daerah) {
        var no = ++nomorCari, r = parseInt($('rs-jarak').value, 10);
        var daftarRadius = [r].concat(RADIUS_CADANGAN.filter(function (x) { return x > r; }));
        kosongkan('Sedang mencari rumah sakit di sekitar ' + daerah + '…');
        peta('rumah sakit dekat ' + lat.toFixed(5) + ',' + lon.toFixed(5), 12);
        function coba(j) {
          var rr = daftarRadius[j];
          status('Mencari rumah sakit dalam radius ' + (rr / 1000) + ' km dari ' + daerah + '…', true);
          return ambilRS(lat, lon, rr).then(function (rs) {
            if (no !== nomorCari) return;                       // ada pencarian baru, abaikan hasil ini
            if (rs.length) { tampilkanDaftar(rs, daerah, rr); return; }
            if (j + 1 < daftarRadius.length) return coba(j + 1);
            status('Belum ada rumah sakit yang tercatat hingga radius ' + (rr / 1000) + ' km.', false);
            kosongkan('Tidak ada data dalam radius ' + (rr / 1000) + ' km. <br><a href="' + linkGoogle('rumah sakit dekat ' + lat + ',' + lon) +
                      '" target="_blank" rel="noopener">Buka pencarian di Google Maps</a>');
          });
        }
        coba(0).catch(function () {
          if (no !== nomorCari) return;
          status('Daftar rumah sakit belum dapat dimuat karena server data sedang sibuk. Peta di samping tetap menampilkan rumah sakit di sekitar ' + daerah + '.', false);
          kosongkan('Silakan coba lagi beberapa saat lagi, atau <br><a href="' + linkGoogle('rumah sakit dekat ' + lat + ',' + lon) +
                    '" target="_blank" rel="noopener">buka pencarian di Google Maps</a>.');
        });
      }

      // ---------- tombol "Gunakan lokasi saya" ----------
      $('rs-lokasi').addEventListener('click', function () {
        if (!navigator.geolocation) { status('Browser Anda tidak mendukung fitur lokasi. Silakan ketik nama daerah Anda.', false); return; }
        status('Meminta izin lokasi… Pilih <b>Izinkan</b> pada browser Anda.', true);
        navigator.geolocation.getCurrentPosition(function (p) {
          $('rs-saran').innerHTML = '';
          tampilkan(p.coords.latitude, p.coords.longitude, 'lokasi Anda');
        }, function () {
          status('Izin lokasi tidak diberikan atau lokasi tidak ditemukan. Silakan ketik nama kota atau kecamatan Anda.', false);
          $('rs-kota').focus();
        }, { enableHighAccuracy: true, timeout: 12000 });
      });

      // ---------- pencarian nama kota / kecamatan ----------
      function pilihLokasi(h, semua) {
        var label = aman(h.nama) + (h.ket ? ' (' + aman(h.ket) + ')' : '');
        var lain = semua.filter(function (x) { return x !== h; }).slice(0, 4);
        $('rs-saran').innerHTML = lain.length ? 'Bukan lokasi ini? Pilih: ' + lain.map(function (x, i) {
          return '<span class="rs-chip" data-j="' + semua.indexOf(x) + '">' + aman(x.nama) + (x.ket ? ', ' + aman(x.ket.split(',').slice(-1)[0]) : '') + '</span>';
        }).join('') : '';
        $('rs-saran').querySelectorAll('.rs-chip').forEach(function (c) {
          c.addEventListener('click', function () { pilihLokasi(semua[+c.dataset.j], semua); });
        });
        tampilkan(h.lat, h.lon, label);
      }
      function cariKota() {
        var k = $('rs-kota').value.trim();
        if (!k) { $('rs-kota').focus(); return; }
        var no = ++nomorCari;
        $('rs-saran').innerHTML = '';
        status('Mencari lokasi “' + aman(k) + '”…', true);
        kosongkan('Sedang mencari lokasi “' + aman(k) + '”…');
        peta('rumah sakit di ' + k, 12);
        cariKoordinat(k).then(function (hasil) {
          if (no !== nomorCari) return;
          if (!hasil.length) {
            status('Lokasi “' + aman(k) + '” belum ditemukan. Coba tambahkan nama kabupaten/kota, misalnya “Lowokwaru, Malang”.', false);
            kosongkan('Peta di samping menampilkan hasil pencarian Google untuk “' + aman(k) + '”. <br><a href="' +
                      linkGoogle('rumah sakit di ' + k) + '" target="_blank" rel="noopener">Buka di Google Maps</a>');
            return;
          }
          pilihLokasi(hasil[0], hasil);
        });
      }
      $('rs-cari').addEventListener('click', cariKota);
      $('rs-kota').addEventListener('keydown', function (e) { if (e.key === 'Enter') cariKota(); });
    })();
    </script>"""
    return gaya + tubuh + skrip


# ---------------------------------------------------------------------
# 6. Data dan model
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


@st.cache_data
def baca_hasil_resmi():
    """Angka resmi dari notebook: batas, nilai di data uji (hasil_uji.csv) dan confusion matrix (hasil_confusion.csv).
    Dipakai agar angka di aplikasi sama dengan notebook walaupun model dilatih ulang di server."""
    if not os.path.exists("hasil_uji.csv"):
        return None
    tabel = pd.read_csv("hasil_uji.csv", index_col=0)
    baris = tabel.loc[[i for i in tabel.index if "CV" in str(i)][0]] if any("CV" in str(i) for i in tabel.index) else tabel.iloc[-1]
    hasil = {k: float(baris[k]) for k in ["Batas", "Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "PR-AUC"] if k in baris}
    if os.path.exists("hasil_confusion.csv"):
        cm = pd.read_csv("hasil_confusion.csv").iloc[0]
        hasil.update({k: int(cm[k]) for k in ["tn", "fp", "fn", "tp"]})
    return hasil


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
def peluang_uji(_paket, data):
    """Skor model untuk setiap pasien di data uji (dipakai ulang saat batas digeser)."""
    _, uji = bagi_data(data)
    return uji["stroke"].to_numpy(), _paket["model"].predict_proba(uji[_paket["fitur"]])[:, 1]


def evaluasi(_paket, data, batas_pakai=None):
    y, peluang = peluang_uji(_paket, data)
    b = _paket["threshold"] if batas_pakai is None else batas_pakai
    tebakan = (peluang >= b).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, tebakan, labels=[0, 1]).ravel()
    return {
        "Accuracy": accuracy_score(y, tebakan), "Precision": precision_score(y, tebakan, zero_division=0),
        "Recall": recall_score(y, tebakan), "F1-score": f1_score(y, tebakan, zero_division=0),
        "ROC-AUC": roc_auc_score(y, peluang), "PR-AUC": average_precision_score(y, peluang),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp), "acak": float(y.mean()),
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
hasil_cv = baca_hasil_cv()
resmi = baca_hasil_resmi()
# Angka resmi selalu diambil dari file hasil notebook (hasil_uji.csv & hasil_confusion.csv) bila ada,
# supaya batas dan angka evaluasi di aplikasi sama dengan notebook, apa pun model yang terbaca
# (paket_model.pkl versi lama atau model yang dilatih ulang otomatis di server).
pakai_resmi = resmi is not None and "Batas" in resmi
batas = resmi["Batas"] if pakai_resmi else paket["threshold"]
nilai = evaluasi(paket, data, batas)
if pakai_resmi:
    nilai.update({k: v for k, v in resmi.items() if k != "Batas"})

# ---------------------------------------------------------------------
# 7. Sidebar
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown(f"""
    <div style="display:flex;align-items:center;gap:10px;margin:4px 0 22px 4px">
      <div style="width:46px;height:46px;border-radius:14px;background:{AVALANCHE};display:flex;align-items:center;justify-content:center">
        {ilustrasi("jantung", 34)}
      </div>
      <div style="line-height:1.1">
        <div style="font-family:'Manrope',sans-serif;font-weight:800;font-size:19px;color:{DEEP_OCEAN}">StrokeCare</div>
        <div style="font-size:12px;color:{WINDSTORM}">Analytics</div>
      </div>
    </div>
    <div style="display:flex;align-items:center;gap:12px;background:{MERAH_MUDA};border-radius:16px;padding:12px 14px;margin-bottom:18px;
                animation:darurat 2.4s ease-in-out infinite">
      {ilustrasi("sirene", 34)}
      <div style="font-size:12.5px;color:{BLACK_PINE};line-height:1.4"><b>Waspadai gejala stroke</b><br>Bila wajah tampak tidak simetris,
      lengan terasa lemah, atau bicara menjadi pelo, <b>segera periksakan diri ke dokter</b>.</div>
    </div>
    <div style="font-size:11.5px;letter-spacing:.08em;color:{ABU};margin:0 0 6px 6px">MENU</div>
    """, unsafe_allow_html=True)
    menu = st.radio("Menu", ["Beranda", "Eksplorasi Data", "Performa Model", "Cek Risiko Stroke", "Rumah Sakit Terdekat",
                             "Tentang Proyek"],
                    label_visibility="collapsed")
    st.markdown(f"""
    <div style="margin-top:26px;background:linear-gradient(160deg,{AVALANCHE},#FFFFFF);border:1px solid #E4EEF4;border-radius:20px;padding:18px;text-align:center">
      <div style="display:flex;justify-content:center;gap:4px">{ilustrasi("tensi", 46)}{ilustrasi("stetoskop", 46)}</div>
      <div style="font-family:'Manrope',sans-serif;font-weight:700;font-size:15px;color:{DEEP_OCEAN};margin-top:8px">Kenali risiko stroke Anda</div>
      <div style="font-size:12px;color:{ABU};margin-top:3px;line-height:1.4">Buka menu <b>Cek Risiko Stroke</b> untuk melihat perkiraan risiko
      beserta saran yang sesuai dengan kondisi Anda.</div>
    </div>
    <div style="font-size:11px;color:{ABU};margin-top:16px;text-align:center">Final Project Data Mining dan Visualisasi<br><b>Kelompok 4</b></div>
    """, unsafe_allow_html=True)

if paket.get("cadangan"):
    st.toast("Model dilatih ulang otomatis karena paket_model.pkl tidak ditemukan atau versinya berbeda.", icon="ℹ️")

# ---------------------------------------------------------------------
# 8. Halaman: Beranda
# ---------------------------------------------------------------------
if menu == "Beranda":
    kepala_halaman("Dashboard", "Ringkasan data pasien dan hasil model prediksi stroke", "Stroke Prediction Dataset")

    jumlah, stroke = len(data), int(data["stroke"].sum())
    tampilkan(kartu_kpi([
        ("orang", "Total pasien", jumlah, 0, "", "data bersih", "Jumlah pasien setelah data dibersihkan"),
        ("jantung", "Pasien stroke", stroke, 0, "", "kasus", "Pasien yang pernah mengalami stroke"),
        ("sel", "Persentase stroke", stroke / jumlah * 100, 1, "%", "sangat tidak seimbang",
         "Hanya sekitar 5 dari 100 pasien yang stroke"),
        ("perisai", "Recall model (data uji)", nilai["Recall"], 2, "", f"{nilai['tp']} dari {nilai['tp'] + nilai['fn']} ditemukan",
         "Porsi pasien stroke yang berhasil dikenali model"),
    ]), 190)

    kiri, kanan = st.columns([1.7, 1], gap="medium")
    with kiri:
        with kartu():
            judul_kartu("Makin tua, risiko makin tinggi", "Pasien stroke di setiap kelompok umur. Ganti tampilan, arahkan kursor, atau klik batang.", "otak")
            kelompok = pd.cut(data["age"], [0, 20, 40, 50, 60, 70, 200], right=False,
                              labels=["< 20", "20–39", "40–49", "50–59", "60–69", "70+"])
            ringkas = data.groupby(kelompok, observed=False)["stroke"].agg(["mean", "sum", "size"])
            persen, kasus, ukuran = ringkas["mean"] * 100, ringkas["sum"], ringkas["size"]
            warna = [MELTING_ICE] * (len(persen) - 1) + [DEEP_OCEAN]
            tip = [f"<b>{k} tahun</b><br>{angka_id(p, 1)}% stroke<br>{angka_id(s)} dari {angka_id(n)} pasien"
                   for k, p, s, n in zip(persen.index, persen, kasus, ukuran)]
            info = [f"<b>{k} tahun:</b> {angka_id(s)} dari {angka_id(n)} pasien pernah stroke, "
                    f"{angka_id(p / (stroke / jumlah * 100), 1)}× rata-rata semua pasien."
                    for k, p, s, n in zip(persen.index, persen, kasus, ukuran)]
            grafik, tombol = grafik_kolom(
                list(persen.index), list(persen.values), warna, lambda v: angka_id(v, 1) + "%", 210,
                garis=stroke / jumlah * 100, keterangan_garis=f"rata-rata {angka_id(stroke / jumlah * 100, 1)}%",
                tip=tip, info=info, nilai2=list(kasus.values), format2=lambda v: f"{angka_id(v)} kasus",
                nama_mode=("Persentase", "Jumlah kasus"))
            tampilkan(bingkai(grafik, "Klik batang umur untuk melihat ceritanya", tombol), 350)
    with kanan:
        with kartu():
            judul_kartu("Komposisi pasien", "Arahkan kursor ke donat untuk melihat angkanya", "orang")
            tampilkan(donat([("Tidak stroke", jumlah - stroke, MELTING_ICE), ("Stroke", stroke, DEEP_OCEAN)],
                            angka_id(stroke / jumlah * 100, 1) + "%", "pasien stroke") + f"""
                <div style="display:flex;justify-content:center;gap:18px;margin-top:14px;font-size:13px">
                  <span><span style="display:inline-block;width:11px;height:11px;border-radius:50%;background:{MELTING_ICE};margin-right:6px"></span>Tidak stroke ({angka_id(jumlah - stroke)})</span>
                  <span><span style="display:inline-block;width:11px;height:11px;border-radius:50%;background:{DEEP_OCEAN};margin-right:6px"></span>Stroke ({stroke})</span>
                </div>""", 300)

    kiri, kanan = st.columns([1.7, 1], gap="medium")
    with kiri:
        with kartu():
            judul_kartu("Kondisi kesehatan ikut bicara", "Persentase stroke pada kelompok yang punya kondisi dibanding yang tidak. Klik batang untuk saran singkat.", "tensi")
            saran_singkat = {
                "Penyakit jantung": "Kontrol rutin ke dokter jantung dan minum obat sesuai resep.",
                "Hipertensi": "Ukur tekanan darah rutin dan kurangi garam.",
                "Gula darah": "Periksa gula darah rutin dan batasi minuman manis.",
            }
            baris = []
            for kolom, label in [("heart_disease", "Penyakit jantung"), ("hypertension", "Hipertensi")]:
                p = data.groupby(kolom)["stroke"].agg(["mean", "sum", "size"])
                for k, teks_sub, w in [(1, "Ya", DEEP_OCEAN), (0, "Tidak", MELTING_ICE)]:
                    m, s, n = p.loc[k]
                    baris.append({"label": f"<b>{label}</b>" if k == 1 else "", "sub": teks_sub, "nilai": m * 100, "warna": w,
                                  "teks": angka_id(m * 100, 1) + "%",
                                  "tip": f"{label}: {teks_sub}<br>{angka_id(s)} dari {angka_id(n)} pasien stroke",
                                  "info": f"<b>{label} ({teks_sub.lower()}):</b> {angka_id(m * 100, 1)}% stroke. 💡 {saran_singkat[label]}"})
            for syarat, teks_sub, w in [(data["avg_glucose_level"] >= 200, "≥ 200 mg/dL", DEEP_OCEAN),
                                        (data["avg_glucose_level"] < 100, "< 100 mg/dL", MELTING_ICE)]:
                g = data.loc[syarat, "stroke"]
                baris.append({"label": "<b>Gula darah</b>" if w == DEEP_OCEAN else "", "sub": teks_sub, "nilai": g.mean() * 100,
                              "warna": w, "teks": angka_id(g.mean() * 100, 1) + "%",
                              "tip": f"Gula darah {teks_sub}<br>{angka_id(g.sum())} dari {angka_id(len(g))} pasien stroke",
                              "info": f"<b>Gula darah {teks_sub}:</b> {angka_id(g.mean() * 100, 1)}% stroke. 💡 {saran_singkat['Gula darah']}"})
            tampilkan(bingkai(grafik_batang(baris, maks=20, lebar_label=140), "Klik batang untuk melihat saran singkat"), 360)
    with kanan:
        with kartu():
            judul_kartu("Kemampuan model", f"{paket['nama_model']} di data uji", "perisai")
            tampilkan(meteran(nilai["Recall"], None, angka_id(nilai["Recall"] * 100) + "%",
                              "pasien stroke berhasil dikenali") + f"""
                <div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;margin-top:14px">
                  <div class="kartu" data-tip="Kemampuan membedakan pasien stroke dan tidak (0,5 = menebak asal, 1 = sempurna)"
                       style="background:{AVALANCHE};border:none;border-radius:14px;padding:8px 6px;text-align:center;box-shadow:none;min-width:0">
                    <div style="font-size:11px;color:{ABU};white-space:nowrap">ROC-AUC</div>
                    <div class="mn" style="font-weight:800;font-size:17px" data-hitung="{nilai['ROC-AUC']}" data-des="2">0</div></div>
                  <div class="kartu" data-tip="Cocok untuk data tidak seimbang. Menebak asal = {angka_id(nilai['acak'], 2)}"
                       style="background:{AVALANCHE};border:none;border-radius:14px;padding:8px 6px;text-align:center;box-shadow:none;min-width:0;animation-delay:.1s">
                    <div style="font-size:11px;color:{ABU};white-space:nowrap">PR-AUC</div>
                    <div class="mn" style="font-weight:800;font-size:17px" data-hitung="{nilai['PR-AUC']}" data-des="2">0</div></div>
                  <div class="kartu" data-tip="Skor di atas batas ini dianggap berisiko (hasil cross-validation di notebook)"
                       style="background:{SUN_BEAM};border:none;border-radius:14px;padding:8px 6px;text-align:center;box-shadow:none;min-width:0;animation-delay:.2s">
                    <div style="font-size:11px;color:{ABU};white-space:nowrap">Batas</div>
                    <div class="mn" style="font-weight:800;font-size:17px">{angka_id(batas, 3)}</div></div>
                </div>""", 300)

    with kartu():
        judul_kartu("Kenali tanda stroke: BE-FAST", "Arahkan kursor atau klik kartu untuk melihat penjelasannya. Penanganan yang cepat sangat menentukan pemulihan.", "sirene")
        tampilkan(fakta_befast(), 170)

# ---------------------------------------------------------------------
# 9. Halaman: Eksplorasi Data
# ---------------------------------------------------------------------
elif menu == "Eksplorasi Data":
    kepala_halaman("Eksplorasi Data", "Lihat hubungan setiap faktor dengan stroke secara interaktif", "Summary statistics",
                   ("grafik", "tetes"))

    with kartu():
        judul_kartu("Saring data", "Pilih rentang umur dan jenis kelamin. Semua grafik di halaman ini ikut berubah.", "orang")
        a, b = st.columns([2, 1])
        rentang = a.slider("Rentang umur (tahun)", 0, int(data["age"].max()) + 1, (0, int(data["age"].max()) + 1))
        jk = b.multiselect("Jenis kelamin", ["Laki-laki", "Perempuan"], default=["Laki-laki", "Perempuan"])
    kode_jk = [k for k, v in ISI["gender"].items() if v in jk] or list(ISI["gender"])
    saring = data[data["age"].between(*rentang) & data["gender"].isin(kode_jk)]

    if len(saring) == 0:
        st.warning("Tidak ada pasien dengan pilihan tersebut. Coba perlebar rentang umur.")
        st.stop()

    tampilkan(kartu_kpi([
        ("orang", "Pasien terpilih", len(saring), 0, "", f"dari {angka_id(len(data))}", "Pasien yang sesuai saringan"),
        ("jantung", "Pasien stroke", int(saring["stroke"].sum()), 0, "", "kasus", "Pasien stroke di data terpilih"),
        ("sel", "Persentase stroke", saring["stroke"].mean() * 100, 1, "%", "di data terpilih", "Persentase stroke di data terpilih"),
        ("tensi", "Median umur", saring["age"].median(), 0, " th", "tahun", "Nilai tengah umur pasien terpilih"),
    ]), 190)

    kiri, kanan = st.columns([1, 1], gap="medium")
    with kiri:
        with kartu():
            judul_kartu("Persentase stroke per kelompok", "Batang paling gelap = persentase tertinggi. Klik batang untuk perbandingan.", "grafik")
            kolom = st.selectbox("Pilih faktor", list(ISI), format_func=lambda k: NAMA[k])
            ringkas = saring.groupby(kolom)["stroke"].agg(["mean", "size", "sum"]).sort_values("mean", ascending=False)
            rata = saring["stroke"].mean() * 100
            baris = [{"label": ISI[kolom].get(i, i), "sub": f"{angka_id(n)} pasien", "nilai": m * 100,
                      "warna": DEEP_OCEAN if j == 0 else MELTING_ICE, "teks": angka_id(m * 100, 1) + "%",
                      "tip": f"<b>{ISI[kolom].get(i, i)}</b><br>{angka_id(s)} dari {angka_id(n)} pasien stroke",
                      "info": f"<b>{ISI[kolom].get(i, i)}:</b> {angka_id(m * 100, 1)}% stroke, "
                              f"{'lebih tinggi' if m * 100 > rata else 'lebih rendah'} dari rata-rata data terpilih ({angka_id(rata, 1)}%)."}
                     for j, (i, (m, n, s)) in enumerate(ringkas.iterrows())]
            tampilkan(bingkai(grafik_batang(baris, maks=max(b["nilai"] for b in baris) * 1.1 or 1, lebar_label=170)),
                      130 + 52 * len(baris))
    with kanan:
        with kartu():
            judul_kartu("Sebaran angka menurut status stroke", "Persentase pasien di setiap rentang nilai. Arahkan kursor ke batang.", "timbangan")
            var = st.selectbox("Pilih variabel", ANGKA, format_func=lambda k: f"{NAMA[k]} ({SATUAN[k]})")
            tepi = np.linspace(saring[var].min(), saring[var].max(), 9)
            potong = pd.cut(saring[var], tepi, include_lowest=True)
            tabel = (pd.crosstab(potong, saring["stroke"], normalize="columns") * 100).reindex(columns=[0, 1], fill_value=0)
            label = [f"{angka_id(i.left)}–{angka_id(i.right)}" for i in tabel.index]
            kolom_html = ""
            maks = tabel.values.max() * 1.15 or 1
            for i, l in enumerate(label):
                batang = ""
                for k, w, nm in [(0, MELTING_ICE, "Tidak stroke"), (1, DEEP_OCEAN, "Stroke")]:
                    t = tabel.iloc[i][k] / maks * 100
                    batang += (f'<div class="bisa-klik" data-tip="<b>{nm}</b><br>{l} {SATUAN[var]}<br>{angka_id(tabel.iloc[i][k], 1)}% pasien" '
                               f'data-info="<b>{nm}, {l} {SATUAN[var]}:</b> {angka_id(tabel.iloc[i][k], 1)}% dari semua pasien {nm.lower()} ada di rentang ini." '
                               f'style="flex:1;height:{t:.1f}%;background:{w};border-radius:6px 6px 3px 3px;transform-origin:bottom;'
                               f'animation:tumbuhY 1s cubic-bezier(.2,.8,.2,1) {i * .06:.2f}s both"></div>')
                kolom_html += f"""
                <div style="flex:1;display:flex;flex-direction:column;align-items:center;min-width:0">
                  <div style="height:190px;width:80%;display:flex;gap:3px;align-items:flex-end">{batang}</div>
                  <div style="margin-top:8px;font-size:11px;color:{ABU};text-align:center;line-height:1.15">{l}</div>
                </div>"""
            tampilkan(bingkai(f"""
                <div style="display:flex;gap:4px">{kolom_html}</div>
                <div style="display:flex;justify-content:center;gap:18px;margin-top:14px;font-size:13px">
                  <span><span style="display:inline-block;width:11px;height:11px;border-radius:3px;background:{MELTING_ICE};margin-right:6px"></span>Tidak stroke</span>
                  <span><span style="display:inline-block;width:11px;height:11px;border-radius:3px;background:{DEEP_OCEAN};margin-right:6px"></span>Stroke</span>
                </div>""", "Klik batang untuk membaca artinya"), 380)
            med = saring.groupby("stroke")[var].median()
            st.caption(f"Median {NAMA[var].lower()}: stroke {angka_id(med.get(1, np.nan), 1)} vs tidak stroke "
                       f"{angka_id(med.get(0, np.nan), 1)} {SATUAN[var]}")

    with kartu():
        judul_kartu("Statistik ringkas", "Nilai rata-rata, median, terkecil, dan terbesar untuk data angka", "grafik")
        stat = saring.groupby("stroke")[ANGKA].agg(["mean", "median", "min", "max"]).T.round(1)
        stat.columns = ["Tidak stroke", "Stroke"][:len(stat.columns)]
        stat.index = [f"{NAMA[a]} · {dict(mean='rata-rata', median='median', min='terkecil', max='terbesar')[b]}"
                      for a, b in stat.index]
        st.dataframe(stat, width="stretch")

# ---------------------------------------------------------------------
# 10. Halaman: Performa Model
# ---------------------------------------------------------------------
elif menu == "Performa Model":
    kepala_halaman("Performa Model", "Perbandingan 4 kombinasi model dan hasil model terpilih di data uji",
                   paket["nama_model"], ("perisai", "grafik"))

    tampilkan(kartu_kpi([
        ("perisai", "Recall", nilai["Recall"], 2, "", "pasien stroke dikenali", "Dari semua pasien stroke, berapa bagian yang dikenali"),
        ("otak", "ROC-AUC", nilai["ROC-AUC"], 2, "", "kemampuan membedakan", "0,5 = menebak asal, 1 = sempurna"),
        ("grafik", "PR-AUC", nilai["PR-AUC"], 2, "", f"menebak asal {angka_id(nilai['acak'], 2)}", "Ukuran utama untuk data tidak seimbang"),
        ("stetoskop", "Precision", nilai["Precision"], 2, "", "yang dicurigai benar stroke", "Dari yang dicurigai, berapa bagian yang benar stroke"),
    ]), 190)
    sumber_model = "paket_model.pkl dari notebook" if not paket.get("cadangan") else "model dilatih ulang otomatis di server"
    st.caption(f"Sumber angka evaluasi: {'hasil_uji.csv dan hasil_confusion.csv (notebook)' if pakai_resmi else 'model di aplikasi'} · "
               f"Model untuk Cek Risiko: {sumber_model} · Batas yang dipakai: {angka_id(batas, 3)}")

    kiri, kanan = st.columns([1.35, 1], gap="medium")
    with kiri:
        with kartu():
            judul_kartu("Hasil 5-fold cross-validation", "Rata-rata ± simpangan baku di data latih. Klik batang untuk penjelasan.", "grafik")
            if hasil_cv is None:
                st.info("File hasil_cv.csv belum ada. Jalankan notebook sampai bagian deployment untuk membuatnya.")
            else:
                ukuran = st.radio("Ukuran", ["PR-AUC", "ROC-AUC", "Recall", "Precision", "F1-score"], horizontal=True)
                urut = hasil_cv.sort_values(ukuran + " rata2", ascending=False).reset_index(drop=True)
                baris = [{"label": r["Model"].replace("Regresi Logistik", "Logistik").replace("Random Forest", "Forest"),
                          "nilai": r[ukuran + " rata2"], "sd": r[ukuran + " sd"],
                          "warna": DEEP_OCEAN if r["Model"] == paket["nama_model"] else MELTING_ICE,
                          "teks": angka_id(r[ukuran + " rata2"], 3),
                          "tip": f"<b>{r['Model']}</b><br>{ukuran} = {r[ukuran]}",
                          "info": f"<b>{r['Model']}:</b> {ukuran} rata-rata {angka_id(r[ukuran + ' rata2'], 3)}, peringkat {j + 1} dari {len(urut)}."
                                  + (" ✅ Model ini yang dipakai di aplikasi." if r["Model"] == paket["nama_model"] else "")}
                         for j, (_, r) in enumerate(urut.iterrows())]
                tampilkan(bingkai(grafik_batang(baris, maks=max(b["nilai"] + b["sd"] for b in baris) * 1.08,
                                                lebar_label=190, lebar_nilai=60)), 290)
                st.caption("Batang biru tua = model yang dipakai di aplikasi. Model dipilih dari PR-AUC tertinggi.")
    with kanan:
        with kartu():
            judul_kartu("Coba geser batas keputusan", "Lihat bagaimana jumlah pasien stroke yang ditemukan ikut berubah", "perisai")
            batas_coba = st.slider("Batas keputusan", 0.05, 0.95, float(round(batas, 2)), 0.01,
                                   help=f"Batas yang dipakai aplikasi (hasil notebook): {angka_id(batas, 3)}")
            # Di posisi awal, tampilkan angka resmi notebook. Saat digeser, angka dihitung ulang oleh model di aplikasi.
            di_awal = abs(batas_coba - batas) < 0.006
            coba = nilai if (pakai_resmi and di_awal) else evaluasi(paket, data, batas_coba)
            batas_tampil = batas if di_awal else batas_coba
            total = coba["tp"] + coba["fn"]
            orang = "".join(
                f'<svg class="bisa-klik" width="100%" viewBox="0 0 24 24" data-tip="Pasien stroke ke-{k + 1}: '
                f'{"ditemukan model ✅" if k < coba["tp"] else "terlewat ❌"}" style="max-width:24px;display:block;margin:auto;animation:pudar .25s ease {k * .02:.3f}s both">'
                f'<circle cx="12" cy="7" r="4" fill="{DEEP_OCEAN if k < coba["tp"] else MELTING_ICE}"/>'
                f'<path d="M4 22v-2a6 6 0 0 1 6-6h4a6 6 0 0 1 6 6v2z" fill="{DEEP_OCEAN if k < coba["tp"] else MELTING_ICE}"/></svg>'
                for k in range(total))
            tampilkan(f"""
                <div style="display:flex;align-items:baseline;gap:8px;flex-wrap:wrap">
                  <span class="mn" style="font-weight:800;font-size:36px;line-height:1" data-hitung="{coba['tp']}">0</span>
                  <span style="font-size:14px;color:{ABU}">dari {total} pasien stroke ditemukan (batas {angka_id(batas_tampil, 3 if di_awal else 2)})</span></div>
                <div style="display:grid;grid-template-columns:repeat(10,minmax(0,1fr));gap:5px 4px;margin:12px 0 12px 0;max-width:330px">{orang}</div>
                <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px">
                  <div style="background:{AVALANCHE};border-radius:14px;padding:8px 10px;min-width:0" data-tip="Pasien stroke yang tidak dikenali model">
                    <div style="font-size:11.5px;color:{ABU}">Terlewat</div><div class="mn" style="font-weight:800;font-size:17px">{coba['fn']} pasien</div></div>
                  <div style="background:{SUN_BEAM};border-radius:14px;padding:8px 10px;min-width:0" data-tip="Pasien sehat yang ikut dicurigai">
                    <div style="font-size:11.5px;color:{ABU}">Salah curiga</div><div class="mn" style="font-weight:800;font-size:17px">{coba['fp']} dari {coba['fp'] + coba['tn']}</div></div>
                </div>
                <div style="font-size:12px;line-height:1.4;color:{ABU};margin-top:10px">Batas lebih rendah → lebih banyak pasien stroke ditemukan,
                tetapi lebih banyak orang sehat ikut dicurigai.<br><b>Recall {angka_id(coba['Recall'], 2)} · Precision {angka_id(coba['Precision'], 2)}</b></div>""", 420)
            if pakai_resmi:
                st.caption("Di posisi awal, angka sama dengan notebook. Saat batas digeser, angka dihitung ulang oleh model di aplikasi "
                           "(dilatih ulang di server), jadi bisa berbeda 1–2 pasien dari notebook.")

    kiri, kanan = st.columns([1, 1.35], gap="medium")
    with kiri:
        with kartu():
            judul_kartu("Confusion matrix", f"Kenyataan dibanding tebakan model, batas {angka_id(batas_tampil, 3 if di_awal else 2)}. Klik kotak.", "stetoskop")
            sel = [("Tidak stroke", "ditebak tidak stroke", coba["tn"], AVALANCHE, BLACK_PINE, "Benar: orang sehat dinyatakan aman."),
                   ("Tidak stroke", "ditebak stroke", coba["fp"], SUN_BEAM, BLACK_PINE, "Salah curiga: orang sehat diminta periksa lebih lanjut. Merepotkan, tapi tidak berbahaya."),
                   ("Stroke", "ditebak tidak stroke", coba["fn"], MELTING_ICE, BLACK_PINE, "Terlewat: pasien stroke tidak dikenali. Ini kesalahan yang paling ingin dihindari."),
                   ("Stroke", "ditebak stroke", coba["tp"], DEEP_OCEAN, "#FFFFFF", "Benar: pasien stroke berhasil dikenali.")]
            kotak = "".join(
                f'<div class="bisa-klik" data-info="<b>{a}, {b} ({v}):</b> {arti}" data-tip="{a}, {b}" '
                f'style="background:{w};color:{t};border-radius:16px;padding:12px 12px;min-width:0;animation:naik .6s ease {i * .12:.2f}s both">'
                f'<div style="font-size:11.5px;line-height:1.3;opacity:.85">{a},<br>{b}</div>'
                f'<div class="mn" style="font-weight:800;font-size:26px;margin-top:4px" data-hitung="{v}">0</div></div>'
                for i, (a, b, v, w, t, arti) in enumerate(sel))
            tampilkan(bingkai(f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:10px">{kotak}</div>',
                              "Klik kotak untuk membaca artinya"), 400)
    with kanan:
        with kartu():
            mdl = paket["model"].named_steps["model"] if hasattr(paket["model"], "named_steps") else None
            try:
                nama_kolom = paket["model"].named_steps["siapkan"].get_feature_names_out()
            except Exception:
                nama_kolom = None
            if mdl is not None and nama_kolom is not None and hasattr(mdl, "feature_importances_"):
                judul_kartu("Faktor paling berpengaruh", "Feature importance Random Forest (total = 1). Klik batang.", "otak")
                seri = pd.Series(mdl.feature_importances_, index=nama_kolom).sort_values(ascending=False).head(7)
            elif mdl is not None and nama_kolom is not None and hasattr(mdl, "coef_"):
                judul_kartu("Faktor paling berpengaruh", "Odds ratio Regresi Logistik (di atas 1 = menaikkan risiko)", "otak")
                seri = pd.Series(np.exp(mdl.coef_[0]), index=nama_kolom).sort_values(ascending=False).head(7)
            else:
                seri = None
            if seri is not None:
                baris = [{"label": nama_fitur_id(k), "nilai": v, "warna": DEEP_OCEAN if i < 3 else MELTING_ICE,
                          "teks": angka_id(v, 2), "tip": f"{nama_fitur_id(k)}: {angka_id(v, 3)}",
                          "info": f"<b>{nama_fitur_id(k)}</b> berada di peringkat {i + 1} faktor paling berpengaruh di model."}
                         for i, (k, v) in enumerate(seri.items())]
                tampilkan(bingkai(grafik_batang(baris, lebar_label=190)), 130 + 40 * len(baris))
            else:
                st.info("Rincian faktor tidak tersedia untuk model ini.")

    if hasil_cv is not None:
        with kartu():
            judul_kartu("Tabel lengkap cross-validation", "Rata-rata ± simpangan baku dari 5 lipatan", "grafik")
            st.dataframe(hasil_cv[["Model", "PR-AUC", "ROC-AUC", "Recall", "Precision", "F1-score"]].set_index("Model"),
                         width="stretch")

# ---------------------------------------------------------------------
# 11. Halaman: Cek Risiko Stroke (dengan saran sesuai keluhan dan kondisi)
# ---------------------------------------------------------------------
elif menu == "Cek Risiko Stroke":
    kepala_halaman("Cek Risiko Stroke", "Isi data kesehatan dan keluhan Anda untuk melihat perkiraan risiko beserta sarannya",
                   f"Batas keputusan {angka_id(batas, 3)}", ("stetoskop", "jantung"))

    # Keluhan: (tingkat, ilustrasi, saran). Tingkat "darurat" memunculkan peringatan merah.
    KELUHAN = {
        "Wajah tiba-tiba tampak tidak simetris (mencong)": ("darurat", "otak", "Salah satu tanda khas stroke (F – Face)."),
        "Lengan atau tungkai tiba-tiba lemah atau mati rasa pada satu sisi": ("darurat", "otak", "Salah satu tanda khas stroke (A – Arm)."),
        "Bicara tiba-tiba pelo atau sulit dipahami": ("darurat", "otak", "Salah satu tanda khas stroke (S – Speech)."),
        "Penglihatan tiba-tiba kabur atau berbayang": ("darurat", "otak", "Dapat menjadi tanda stroke (E – Eyes)."),
        "Pusing berputar atau kehilangan keseimbangan secara mendadak": ("darurat", "otak", "Dapat menjadi tanda stroke (B – Balance)."),
        "Sakit kepala sangat hebat yang muncul tiba-tiba": ("darurat", "otak", "Dapat menandakan perdarahan di otak."),
        "Nyeri dada atau dada terasa berat seperti ditekan": ("darurat", "jantung", "Dapat menjadi tanda serangan jantung."),
        "Sesak napas berat yang muncul tiba-tiba": ("darurat", "jantung", "Dapat menandakan gangguan jantung atau paru yang serius."),
        "Jantung berdebar atau detak jantung terasa tidak teratur": (
            "segera", "jantung",
            "Sebaiknya periksakan diri ke dokter dalam beberapa hari ke depan untuk menjalani pemeriksaan rekam jantung (EKG). "
            "Irama jantung yang tidak teratur, seperti fibrilasi atrium, dapat memicu terbentuknya bekuan darah yang berisiko menyebabkan stroke."),
        "Sakit kepala atau tengkuk terasa berat dan sering kambuh": (
            "segera", "tensi",
            "Lakukan pengukuran tekanan darah. Hipertensi sering kali tidak menimbulkan gejala, sehingga keluhan ini menjadi alasan "
            "yang tepat untuk memeriksakan diri."),
        "Sering haus, sering buang air kecil, atau luka sulit sembuh": (
            "segera", "tetes",
            "Keluhan ini merupakan tanda umum kadar gula darah tinggi. Lakukan pemeriksaan gula darah puasa atau HbA1c "
            "di puskesmas atau klinik terdekat."),
        "Kesemutan atau kebas yang sering muncul": (
            "segera", "tetes",
            "Keluhan ini dapat berkaitan dengan kadar gula darah atau gangguan saraf. Konsultasikan dengan dokter, terutama bila "
            "keluhan makin sering atau memberat. Bila muncul tiba-tiba pada satu sisi tubuh, segera cari pertolongan medis."),
        "Mudah lelah atau jarang bergerak": (
            "gaya", "aktivitas",
            "Mulailah secara bertahap, misalnya berjalan kaki 10 menit setelah makan, lalu tingkatkan hingga total 150 menit "
            "aktivitas fisik intensitas sedang per minggu."),
        "Mendengkur keras atau sering terbangun saat tidur": (
            "gaya", "tidur",
            "Mendengkur keras yang disertai henti napas sesaat dapat menjadi tanda sleep apnea, kondisi yang berkaitan dengan "
            "tekanan darah tinggi. Sampaikan keluhan ini kepada dokter."),
        "Sering merasa stres atau cemas": (
            "gaya", "otak",
            "Luangkan waktu untuk relaksasi, seperti latihan napas dalam selama 5 menit, tidur yang cukup, dan berbagi cerita "
            "dengan orang terdekat. Stres berkepanjangan dapat meningkatkan tekanan darah."),
    }

    kiri, kanan = st.columns([1.15, 1], gap="medium")
    with kiri:
        with kartu():
            judul_kartu("Data kesehatan", "Data Anda hanya diproses di aplikasi ini dan tidak disimpan", "stetoskop")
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
                st.markdown(f'<div class="kepala-kartu" style="margin-top:8px">{ilustrasi("aktivitas", 30)}'
                            f'<p class="judul-kartu" style="font-size:16px">Kebiasaan dan keluhan</p></div>', unsafe_allow_html=True)
                aktivitas = st.select_slider("Seberapa sering Anda berolahraga atau aktif bergerak?",
                                             ["Hampir tidak pernah", "1–2 kali seminggu", "3 kali atau lebih seminggu"],
                                             value="1–2 kali seminggu")
                keluhan = st.multiselect("Keluhan yang sedang Anda rasakan (boleh pilih lebih dari satu)", list(KELUHAN),
                                         placeholder="Pilih keluhan, atau kosongkan bila tidak ada")
                kirim = st.form_submit_button("Cek risiko dan lihat saran", width="stretch")
            if kirim:
                balik = lambda kolom, teks: {v: k for k, v in ISI[kolom].items()}[teks]
                masukan = pd.DataFrame([{
                    "hypertension": balik("hypertension", hyper), "heart_disease": balik("heart_disease", heart),
                    "ever_married": balik("ever_married", married), "work_type": balik("work_type", work),
                    "smoking_status": balik("smoking_status", smoking),
                    "age": float(age), "avg_glucose_level": avg_glucose_level, "bmi": bmi,
                }])[paket["fitur"]]
                # simulasi: skor jika faktor yang bisa diubah diperbaiki
                skenario = {}
                if masukan.loc[0, "smoking_status"] == "smokes":
                    skenario["Berhenti merokok"] = {"smoking_status": "formerly smoked"}
                if bmi >= 25:
                    skenario["BMI turun ke 24,9"] = {"bmi": 24.9}
                if avg_glucose_level >= 140:
                    skenario["Gula darah turun ke 110"] = {"avg_glucose_level": 110.0}
                if len(skenario) > 1:
                    gabung = {}
                    for ubah in skenario.values():
                        gabung.update(ubah)
                    skenario["Semua perubahan di atas"] = gabung
                skor_skenario = {}
                for nama_s, ubah in skenario.items():
                    m2 = masukan.copy()
                    for k, v in ubah.items():
                        m2.loc[0, k] = v
                    skor_skenario[nama_s] = float(paket["model"].predict_proba(m2)[0, 1])
                st.session_state["hasil"] = {
                    "skor": float(paket["model"].predict_proba(masukan)[0, 1]),
                    "umur": age, "gula": avg_glucose_level, "bmi": bmi, "hiper": hyper, "jantung": heart,
                    "rokok": smoking, "aktivitas": aktivitas, "keluhan": keluhan, "skenario": skor_skenario,
                }

    with kanan:
        with kartu():
            judul_kartu("Hasil perkiraan", "Skor dari model, dibandingkan dengan batas keputusan", "perisai")
            hasil = st.session_state.get("hasil")
            if not hasil:
                tampilkan(f"""
                    <div style="display:flex;justify-content:center;gap:10px;margin:6px 0 4px 0">
                      {ilustrasi("otak", 70)}{ilustrasi("jantung", 70)}{ilustrasi("tensi", 70)}</div>
                    {meteran(0, batas, "–", "isi data lalu tekan tombol", MELTING_ICE)}
                    <div style="margin-top:16px;background:{AVALANCHE};border-radius:16px;padding:14px 16px;font-size:13.5px;color:{DEEP_OCEAN}">
                      Skor di atas batas menunjukkan model mendeteksi adanya risiko stroke. Pilih juga keluhan yang Anda rasakan agar saran yang diberikan lebih sesuai.
                    </div>""", 420)
            else:
                skor = hasil["skor"]
                tinggi_risiko = skor >= batas
                warna = MERAH if tinggi_risiko else HIJAU
                status = "Perlu perhatian" if tinggi_risiko else "Risiko rendah"
                pesan = ("Skor berada di atas batas. Sebaiknya konsultasikan kondisi Anda dengan dokter untuk pemeriksaan lebih lanjut."
                         if tinggi_risiko else "Skor berada di bawah batas. Tetap jaga pola hidup sehat dan lakukan pemeriksaan kesehatan secara rutin.")
                ada_darurat = any(KELUHAN.get(k, ("",))[0] == "darurat" for k in hasil["keluhan"])
                peringatan = (f'<div style="margin-top:12px;display:flex;gap:10px;align-items:center;background:{MERAH};color:#fff;'
                              f'border-radius:14px;padding:10px 14px;font-size:13.5px;animation:darurat 1.6s infinite">'
                              f'{ikon("phone", "#fff", 18)}<div><b>Terdapat keluhan yang perlu penanganan segera.</b> Jangan menunggu hasil skor, '
                              f'segera periksakan diri ke IGD atau dokter terdekat.</div></div>') if ada_darurat else ""
                tampilkan(f"""
                    <div style="display:flex;justify-content:center;margin-bottom:-6px">{ilustrasi("jantung" if tinggi_risiko else "perisai", 56)}</div>
                    {meteran(skor, batas, angka_id(skor * 100) + "%", "skor risiko", warna)}
                    <div style="text-align:center;margin-top:10px">
                      <span class="chip" style="background:{warna};color:#fff;font-size:14px;{'animation:darurat 1.8s infinite' if tinggi_risiko else ''}">
                        {ikon("alert" if tinggi_risiko else "check", "#fff", 16)}{status}</span>
                      <div style="font-size:13.5px;color:{ABU};margin-top:8px">{pesan}</div>
                    </div>{peringatan}""", 330 + (70 if ada_darurat else 0))
            st.caption("Skor ini adalah hasil model statistik dari data latih, bukan diagnosis dokter.")

    hasil = st.session_state.get("hasil")
    if hasil:
        # ----- 1) peringatan darurat jika ada keluhan tanda bahaya -----
        darurat = [k for k in hasil["keluhan"] if KELUHAN.get(k, ("",))[0] == "darurat"]
        if darurat:
            daftar_darurat = "".join(f"<li>{k}</li>" for k in darurat)
            st.markdown(
                f'<div class="kotak-darurat">{ilustrasi("sirene", 72)}'
                f'<div style="flex:1;min-width:240px">'
                f'<div style="font-family:Manrope,sans-serif;font-weight:800;font-size:19px;color:{MERAH}">Keluhan Anda dapat menjadi tanda kondisi gawat darurat</div>'
                f'<ul>{daftar_darurat}</ul>'
                f'<div style="font-size:14px;line-height:1.55"><b>Segera periksakan diri ke IGD rumah sakit terdekat.</b> Mintalah bantuan orang lain '
                f'untuk mengantar Anda dan hindari menyetir sendiri. Bila diperlukan, hubungi layanan gawat darurat <b>119</b> (bebas biaya). '
                f'Catat waktu pertama kali gejala muncul, karena informasi ini penting bagi dokter. Lihat rumah sakit terdekat di bawah.</div></div>'
                f'<div style="width:84px;height:84px;border-radius:50%;background:{MERAH};color:#fff;display:flex;flex-direction:column;'
                f'align-items:center;justify-content:center;animation:denyut 1.2s infinite;flex:0 0 84px">{ikon("hospital", "#fff", 26)}'
                f'<span style="font-family:Manrope,sans-serif;font-weight:800;font-size:18px">IGD</span></div></div>',
                unsafe_allow_html=True)

        if darurat:
            with kartu():
                judul_kartu("Rumah sakit terdekat", "Temukan IGD terdekat dari lokasi Anda", "rs")
                tampilkan(pencari_rs(360), 520)

        # ----- 2) saran sesuai kondisi dan keluhan -----
        saran = []   # (ilustrasi, judul, isi, tingkat)
        for k in hasil["keluhan"]:
            if k not in KELUHAN:
                continue
            tingkat, gb, isi = KELUHAN[k]
            if tingkat != "darurat":
                saran.append((gb, k, isi, tingkat))
        if hasil["hiper"] == "Ya":
            saran.append(("tensi", "Hipertensi", "Ukur tekanan darah secara rutin dan catat hasilnya. Konsumsi obat sesuai anjuran dokter dan jangan "
                          "menghentikannya tanpa berkonsultasi. Batasi asupan garam maksimal 1 sendok teh (5 gram) per hari.", "segera"))
        if hasil["jantung"] == "Ya":
            saran.append(("stetoskop", "Penyakit jantung", "Lakukan kontrol rutin ke dokter spesialis jantung. Tanyakan apakah Anda memerlukan "
                          "pemeriksaan irama jantung (EKG) atau obat pencegah penggumpalan darah.", "segera"))
        if hasil["gula"] >= 200:
            saran.append(("tetes", f"Gula darah {angka_id(hasil['gula'])} mg/dL (tinggi)", "Kadar gula darah Anda tergolong tinggi. Konsultasikan ke dokter untuk "
                          "pemeriksaan gula darah puasa atau HbA1c, karena gula darah yang tidak terkontrol dapat merusak pembuluh darah.", "segera"))
        elif hasil["gula"] >= 140:
            saran.append(("tetes", f"Gula darah {angka_id(hasil['gula'])} mg/dL (agak tinggi)", "Lakukan pemeriksaan ulang kadar gula darah. Kurangi minuman "
                          "manis dan asupan karbohidrat berlebih, lalu perbanyak sayur dan sumber protein.", "gaya"))
        if hasil["bmi"] >= 30:
            saran.append(("timbangan", f"BMI {angka_id(hasil['bmi'], 1)} (obesitas)", "Turunkan berat badan secara bertahap. Penurunan 5–10% saja sudah "
                          "membantu mengendalikan tekanan darah dan gula darah. Konsultasikan pola makan yang tepat dengan dokter atau ahli gizi.", "segera"))
        elif hasil["bmi"] >= 25:
            saran.append(("timbangan", f"BMI {angka_id(hasil['bmi'], 1)} (berat badan berlebih)", "Atur porsi makan dan tingkatkan aktivitas "
                          "fisik agar BMI mendekati rentang normal (18,5–24,9).", "gaya"))
        elif hasil["bmi"] < 18.5:
            saran.append(("apel", f"BMI {angka_id(hasil['bmi'], 1)} (berat badan kurang)", "Konsumsi makanan bergizi seimbang secara teratur. "
                          "Bila berat badan turun tanpa sebab yang jelas, sebaiknya periksakan diri ke dokter.", "gaya"))
        if hasil["rokok"] == "Masih merokok":
            saran.append(("rokok", "Masih merokok", "Berhenti merokok merupakan langkah paling efektif untuk menurunkan risiko stroke. "
                          "Anda dapat memanfaatkan layanan konseling gratis Quit Line Kemenkes di 0-800-177-6565.", "segera"))
        elif hasil["rokok"] == "Pernah merokok":
            saran.append(("rokok", "Sudah berhenti merokok", "Keputusan yang tepat. Pertahankan dan hindari paparan asap rokok dari orang lain.", "baik"))
        if hasil["aktivitas"] == "Hampir tidak pernah":
            saran.append(("aktivitas", "Kurang aktif bergerak", "Targetkan aktivitas fisik intensitas sedang minimal 150 menit per minggu, "
                          "misalnya jalan cepat 30 menit selama 5 hari.", "gaya"))
        elif hasil["aktivitas"] == "1–2 kali seminggu":
            saran.append(("aktivitas", "Aktivitas fisik", "Kebiasaan yang sudah baik. Tingkatkan secara bertahap hingga mencapai total 150 menit per minggu.", "gaya"))
        else:
            saran.append(("aktivitas", "Aktif bergerak", "Pertahankan kebiasaan baik ini untuk menjaga kesehatan jantung dan pembuluh darah.", "baik"))
        if hasil["umur"] >= 55:
            saran.append(("stetoskop", f"Usia {hasil['umur']} tahun", "Risiko stroke meningkat seiring bertambahnya usia. Lakukan pemeriksaan tekanan darah, "
                          "gula darah, dan kolesterol secara rutin, minimal setahun sekali.", "gaya"))
        # saran umum yang selalu muncul
        saran += [("apel", "Pola makan sehat", "Perbanyak konsumsi sayur, buah, dan ikan. Batasi makanan tinggi garam, lemak jenuh, dan gorengan.", "baik"),
                  ("air", "Kebutuhan cairan", "Cukupi kebutuhan cairan harian dengan air putih dan batasi minuman tinggi gula.", "baik"),
                  ("tidur", "Tidur yang cukup", "Usahakan tidur malam selama 7–9 jam untuk membantu menjaga kesehatan tubuh.", "baik")]

        gaya_tingkat = {"segera": (SUN_BEAM, KUNING, "Perlu diperiksa"), "gaya": (AVALANCHE, WINDSTORM, "Ubah kebiasaan"),
                        "baik": ("#E6F4EC", HIJAU, "Pertahankan")}
        kartu_saran = ""
        for i, (gb, judul, isi, tingkat) in enumerate(saran):
            latar, garis, label = gaya_tingkat[tingkat]
            kartu_saran += (
                f'<div class="kartu-saran" style="border-left:5px solid {garis};animation-delay:{i * .06:.2f}s">'
                f'<div style="background:{latar};border-radius:16px;padding:6px;flex:0 0 auto">{ilustrasi(gb, 52)}</div>'
                f'<div style="flex:1;min-width:0"><span class="chip-saran" style="background:{latar}">{label}</span>'
                f'<div class="judul-saran">{judul}</div><div class="isi-saran">{isi}</div></div></div>')
        with kartu():
            judul_kartu("Saran sesuai kondisi dan keluhan Anda", f"{len(saran)} saran, diurutkan dari keluhan, kondisi, lalu kebiasaan sehat", "stetoskop")
            st.markdown(f'<div class="grid-saran">{kartu_saran}</div>', unsafe_allow_html=True)

        # ----- 3) simulasi perubahan gaya hidup -----
        if hasil["skenario"]:
            with kartu():
                judul_kartu("Simulasi: bagaimana jika...?", "Perkiraan skor bila faktor yang dapat diubah diperbaiki. Klik batang untuk detailnya.", "grafik")
                data_sim = [("Kondisi sekarang", hasil["skor"])] + list(hasil["skenario"].items())
                baris = [{"label": nm, "nilai": s * 100, "warna": MERAH if i == 0 else (HIJAU if s < hasil["skor"] else MELTING_ICE),
                          "teks": angka_id(s * 100) + "%", "tip": f"{nm}: skor {angka_id(s * 100)}%",
                          "info": (f"<b>{nm}:</b> skor {angka_id(s * 100)}%"
                                   + ("" if i == 0 else f", {'turun' if s < hasil['skor'] else 'tidak turun'} "
                                      f"{angka_id(abs(hasil['skor'] - s) * 100)} poin dibanding kondisi sekarang."))}
                         for i, (nm, s) in enumerate(data_sim)]
                tampilkan(bingkai(grafik_batang(baris, maks=100, lebar_label=190, lebar_nilai=56)), 130 + 42 * len(baris))
                st.caption("Simulasi ini memakai model statistik (Random Forest): hasilnya menunjukkan pola di data, bukan janji bahwa risiko "
                           "pasti turun sebesar itu. Karena itu, gabungan beberapa perubahan tidak selalu memberi skor paling rendah.")

# ---------------------------------------------------------------------
# 12. Halaman: Rumah Sakit Terdekat
# ---------------------------------------------------------------------
elif menu == "Rumah Sakit Terdekat":
    kepala_halaman("Rumah Sakit Terdekat", "Temukan rumah sakit dan IGD di sekitar lokasi Anda", "OpenStreetMap + Google Maps",
                   ("rs", "stetoskop"))
    with kartu():
        judul_kartu("Cari rumah sakit", "Gunakan lokasi Anda saat ini atau ketik nama kota/kecamatan tempat Anda berada", "rs")
        tampilkan(pencari_rs(430), 590)
    kiri, kanan = st.columns([1.6, 1], gap="medium")
    with kiri:
        with kartu():
            judul_kartu("Kapan harus segera ke IGD?", "Kenali tanda stroke dengan metode BE-FAST", "sirene")
            tampilkan(fakta_befast(140), 160)
    with kanan:
        with kartu():
            judul_kartu("Persiapan sebelum berangkat", gambar="stetoskop")
            st.markdown(
                "- Catat **waktu pertama kali gejala muncul**.\n"
                "- Bawa **kartu identitas, kartu BPJS/asuransi**, dan daftar obat yang sedang dikonsumsi.\n"
                "- Mintalah bantuan orang lain untuk mengantar dan **hindari menyetir sendiri**.\n"
                "- Dalam kondisi gawat darurat, Anda juga dapat menghubungi layanan **119** (bebas biaya).")

# ---------------------------------------------------------------------
# 13. Halaman: Tentang Proyek
# ---------------------------------------------------------------------
else:
    kepala_halaman("Tentang Proyek", "Latar belakang, tujuan, dan alur analisis", "Final Project DMV", ("grafik", "otak"))

    kiri, kanan = st.columns([1, 1], gap="medium")
    with kiri:
        with kartu():
            judul_kartu("Latar belakang", gambar="otak")
            st.write("Stroke sering datang tiba-tiba, padahal tandanya, seperti umur lanjut, hipertensi, penyakit jantung, "
                     "dan gula darah tinggi, sering sudah ada sejak lama. Proyek ini memakai data kesehatan untuk "
                     "membangun model yang memperkirakan risiko stroke, lalu memasangnya di aplikasi ini agar mudah dicoba.")
            judul_kartu("Pertanyaan yang dijawab", gambar="grafik")
            tampilkan("".join(
                f'<div class="kartu" style="display:flex;gap:12px;align-items:center;background:{AVALANCHE};border:none;box-shadow:none;'
                f'border-radius:16px;padding:10px 14px;margin:8px 0;animation-delay:{i * .1:.1f}s">{ilustrasi(gb, 40)}'
                f'<div style="font-size:14px;font-weight:500">{q}</div></div>'
                for i, (q, gb) in enumerate([("Seperti apa profil pasien stroke?", "orang"),
                                             ("Faktor apa yang paling berhubungan dengan stroke?", "tensi"),
                                             ("Model mana yang lebih baik?", "perisai"),
                                             ("Bagaimana agar hasilnya bisa dipakai publik?", "stetoskop")])), 300)
    with kanan:
        with kartu():
            judul_kartu("Alur analisis", "Arahkan kursor ke setiap langkah", "grafik")
            langkah = [("Preprocessing", "Hapus id dan gender Other, gabung Never_worked + children, isi BMI dengan median data latih", "tetes"),
                       ("Eksplorasi", "Statistik ringkas dan visualisasi", "grafik"),
                       ("Seleksi fitur", "Chi-Square dan Mann-Whitney di data latih, 8 fitur terpilih", "otak"),
                       ("Modeling", "Regresi Logistik dan Random Forest, masing-masing dengan SMOTENC dan class_weight", "pil"),
                       ("Evaluasi", "5-fold cross-validation, PR-AUC sebagai penentu, lalu diuji di data uji", "perisai"),
                       ("Deployment", "Aplikasi Streamlit ini", "jantung")]
            tampilkan("".join(
                f'<div style="display:flex;gap:14px;animation:naik .5s ease {i * .12:.2f}s both">'
                f'<div style="display:flex;flex-direction:column;align-items:center">'
                f'<div style="width:40px;height:40px;border-radius:50%;background:{AVALANCHE};display:flex;align-items:center;justify-content:center">'
                f'{ilustrasi(gb, 30)}</div>'
                + (f'<div style="width:2px;flex:1;background:{MELTING_ICE};margin:3px 0"></div>' if i < 5 else "") +
                f'</div><div class="bisa-klik" data-tip="Langkah {i + 1} dari 6" style="padding-bottom:12px">'
                f'<div style="font-weight:600;font-size:14.5px"><span class="mn" style="color:{WINDSTORM}">{i + 1}.</span> {t}</div>'
                f'<div style="font-size:13px;color:{ABU}">{d}</div></div></div>'
                for i, (t, d, gb) in enumerate(langkah)), 410)

    with kartu():
        judul_kartu("Kebiasaan sehat untuk mencegah stroke", "Faktor risiko yang bisa dikendalikan", "jantung")
        kebiasaan = [("tensi", "Cek tekanan darah"), ("tetes", "Kontrol gula darah"), ("rokok", "Berhenti merokok"),
                     ("aktivitas", "Aktif bergerak"), ("apel", "Makan sehat"), ("tidur", "Tidur cukup")]
        tampilkan('<div style="display:flex;gap:12px">' + "".join(
            f'<div class="kartu" style="flex:1;min-width:0;text-align:center;padding:14px 8px;animation-delay:{i * .08:.2f}s">'
            f'<div style="display:flex;justify-content:center">{ilustrasi(gb, 58)}</div>'
            f'<div style="font-size:13px;font-weight:600;margin-top:8px">{t}</div></div>'
            for i, (gb, t) in enumerate(kebiasaan)) + "</div>", 150)

    with kartu():
        judul_kartu("Sumber data dan tim", gambar="orang")
        st.write("Data: Stroke Prediction Dataset (fedesoriano, Kaggle), 5.110 pasien dan 12 kolom.")
        anggota = [("Fricilia Chariza", "5003241024"), ("Alifia Hamida Yasmin", "5003241042"),
                   ("Harles Azmi Dayinta Eka", "5003241058")]
        st.markdown(
            '<div style="font-size:14px;color:#5B6B78;margin:4px 0 8px 0">Disusun oleh <b>Kelompok 4</b>:</div>'
            '<div style="display:flex;gap:10px;flex-wrap:wrap">' + "".join(
                f'<div style="display:flex;align-items:center;gap:10px;background:{AVALANCHE};border-radius:16px;padding:10px 14px;'
                f'flex:1;min-width:220px;animation:muncul .6s ease {i * .12:.2f}s both">{ilustrasi("orang", 36)}'
                f'<div style="line-height:1.3"><div style="font-family:Manrope,sans-serif;font-weight:700;font-size:14.5px;color:{BLACK_PINE}">{nama}</div>'
                f'<div style="font-size:12.5px;color:{ABU}">NRP {nrp}</div></div></div>'
                for i, (nama, nrp) in enumerate(anggota)) + "</div>",
            unsafe_allow_html=True)
