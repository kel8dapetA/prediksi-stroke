# StrokeCare Analytics

Aplikasi Streamlit untuk Final Project Data Mining dan Visualisasi: prediksi risiko stroke
dengan Regresi Logistik dan Random Forest (Stroke Prediction Dataset, Kaggle).

## Isi repository

| File | Fungsi |
|---|---|
| `app.py` | Kode aplikasi (5 halaman: Beranda, Eksplorasi Data, Performa Model, Cek Risiko Stroke, Tentang Proyek) |
| `requirements.txt` | Daftar library yang dipasang Streamlit Cloud |
| `.streamlit/config.toml` | Warna tema aplikasi |
| `data_bersih.csv` | Data bersih dari notebook |
| `hasil_cv.csv` | Hasil 5-fold cross-validation 4 model dari notebook |
| `hasil_uji.csv` | Hasil model terpilih di data uji dari notebook |
| `paket_model.pkl` | (opsional) Model dari notebook. Jika tidak ada atau versinya berbeda, aplikasi melatih ulang model secara otomatis |

## Menjalankan di komputer sendiri

```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud

1. Upload semua file di atas ke repository GitHub (termasuk folder `.streamlit`).
2. Buka share.streamlit.io, login dengan akun GitHub, lalu klik **Create app**.
3. Pilih repository ini, isi **Main file path** dengan `app.py`, lalu klik **Deploy**.
