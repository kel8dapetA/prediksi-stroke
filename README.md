# StrokeCare Analytics

Aplikasi Streamlit untuk Final Project Data Mining dan Visualisasi: prediksi risiko stroke
dengan Regresi Logistik dan Random Forest (Stroke Prediction Dataset, Kaggle).

## ✨ Animasi & interaksi

| Bagian | Yang bisa dilakukan |
|---|---|
| Semua halaman | Banner dengan sel darah mengalir, garis EKG, ilustrasi otak & jantung berdetak, angka bpm yang berubah |
| Kartu angka (KPI) | Angka berjalan dari 0, ilustrasi kesehatan bergerak, tooltip saat kursor diarahkan |
| Grafik batang | Tumbuh saat dibuka, **tooltip** saat kursor diarahkan, **klik** untuk keterangan (batang lain meredup), tombol **putar ulang** |
| Grafik umur (Beranda) | Tombol **Persentase / Jumlah kasus**: batang bergerak ke tinggi baru |
| Donat (Beranda) | Arahkan kursor ke potongan: angka di tengah berganti |
| Kartu BE-FAST (Beranda) | Arahkan kursor atau klik untuk membalik kartu tanda stroke |
| Performa Model | **Geser batas keputusan** dan lihat jumlah pasien yang ditemukan, terlewat, dan confusion matrix ikut berubah |
| Cek Risiko Stroke | Input **keluhan** dan **aktivitas fisik** → peringatan darurat (119) bila ada tanda bahaya, **kartu saran** sesuai kondisi & keluhan, dan **simulasi "bagaimana jika"** (berhenti merokok, BMI turun, gula darah turun) |
| Rumah Sakit Terdekat | Tombol **Gunakan lokasi saya** (izin lokasi dari browser) atau ketik nama kota/kecamatan → daftar rumah sakit terdekat beserta jarak, label IGD, tombol **Petunjuk arah** dan **Telepon**, serta peta. Juga muncul otomatis di halaman Cek Risiko bila ada keluhan gawat darurat |
| Tentang Proyek | Alur analisis dan kebiasaan sehat dengan ilustrasi bergerak |

Data rumah sakit diambil dari OpenStreetMap (Overpass API & Nominatim) dan peta dari Google Maps, langsung di browser pengguna. Lokasi pengguna tidak dikirim ke server aplikasi dan tidak disimpan.

Semua grafik dan ilustrasi dibuat sendiri dengan HTML + CSS + sedikit JavaScript
(tanpa library grafik tambahan). Animasi otomatis mati jika perangkat pengguna memakai mode "kurangi gerakan".

Nomor yang dipakai di saran: **119** (layanan gawat darurat medik Kemenkes, bebas biaya) dan
**0-800-177-6565** (Quit Line berhenti merokok Kemenkes, bebas biaya).

## Isi repository

| File | Fungsi |
|---|---|
| `app.py` | Kode aplikasi (5 halaman: Beranda, Eksplorasi Data, Performa Model, Cek Risiko Stroke, Tentang Proyek) |
| `requirements.txt` | Daftar library yang dipasang Streamlit Cloud |
| `.streamlit/config.toml` | Warna tema aplikasi |
| `data_bersih.csv` | Data bersih dari notebook |
| `hasil_cv.csv` | Hasil 5-fold cross-validation 4 model dari notebook |
| `hasil_uji.csv` | Hasil model terpilih di data uji dari notebook (termasuk **batas keputusan 0,337**) |
| `hasil_confusion.csv` | Confusion matrix dari notebook (tn, fp, fn, tp = 716, 256, 9, 41) |
| `paket_model.pkl` | (opsional) Model dari notebook. Jika tidak ada atau versinya berbeda, aplikasi melatih ulang model secara otomatis |

## Angka di aplikasi = angka di notebook

- Jika `paket_model.pkl` ada dan bisa dibuka, semua angka dihitung langsung dari model notebook.
- Jika tidak (model dilatih ulang otomatis di server), **batas keputusan, Recall, Precision, ROC-AUC, PR-AUC,
  dan confusion matrix diambil dari `hasil_uji.csv` dan `hasil_confusion.csv`**, jadi tetap sama dengan notebook.

Untuk membuat `hasil_confusion.csv` langsung dari notebook, tambahkan baris ini di sel penyimpanan (bagian Deployment):

```python
pd.DataFrame([{'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp}]).to_csv('hasil_confusion.csv', index=False)
```

## Menjalankan di komputer sendiri

```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud

1. Upload semua file di atas ke repository GitHub (termasuk folder `.streamlit`).
2. Buka share.streamlit.io, login dengan akun GitHub, lalu klik **Create app**.
3. Pilih repository ini, isi **Main file path** dengan `app.py`, lalu klik **Deploy**.

Kalau repository lama sudah online, cukup ganti `app.py` (dan `README.md`) lewat
**Add file → Upload files → Commit changes**. Aplikasi akan diperbarui otomatis dalam 1–2 menit.

## Cara mengedit

| Ingin mengubah | Lokasi di `app.py` |
|---|---|
| Warna | bagian **1** (`DEEP_OCEAN`, `MERAH`, dll.) |
| Animasi (kecepatan, gerakan) | `KEYFRAMES` di bagian **2** |
| Ilustrasi kesehatan | `SVG_ILUSTRASI` di bagian **3** (pakai: `ilustrasi("jantung", 56)`) |
| Daftar keluhan dan sarannya | `KELUHAN` di halaman Cek Risiko Stroke (bagian **11**) |
| Saran berdasarkan kondisi | daftar `saran.append(...)` di bagian **11** |

> Skor dan saran di aplikasi ini berasal dari model statistik dan informasi kesehatan umum, bukan pengganti diagnosis dokter.
