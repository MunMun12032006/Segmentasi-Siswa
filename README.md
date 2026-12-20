# Segmentasi Siswa Berdasarkan Nilai Ujian (K-Means)

Aplikasi Streamlit multipage untuk mengelompokkan siswa menjadi tiga segmen
(Kemampuan Rendah, Sedang, Tinggi) berdasarkan skor Math, Reading, dan Writing.

- **Dataset:** Students Performance in Exams (1.000 siswa)
- **Algoritma:** K-Means (dibandingkan dengan AGNES/Ward, K = 3)
- **Halaman:** Halaman Utama, EDA (interaktif), Prediksi Segmen

## Struktur Folder
```
prediksi_segmen_siswa/
├── streamlit_app.py            # pengatur navigasi (file utama)
├── halaman_utama.py
├── hal_eda.py                  # EDA
├── hal_prediksi.py             # prediksi segmen
├── utils.py                    # fungsi bersama
├── model_klaster_siswa.pkl     # pipeline StandardScaler + K-Means
├── metadata_klaster.json       # nama segmen, profil, metrik evaluasi
├── requirements.txt
└── dataset/
    └── StudentsPerformance_bersih.csv
```

## Menjalankan Secara Lokal
```
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Catatan Versi
Model `.pkl` harus dimuat dengan versi scikit-learn yang sama seperti saat dilatih.
Sesuaikan baris `scikit-learn` pada `requirements.txt` dengan versi yang dicetak
pada sel terakhir notebook (contoh: `scikit-learn==1.6.1`).

## Deployment (Streamlit Community Cloud)
1. Unggah seluruh isi folder ini ke repositori GitHub.
2. Buka share.streamlit.io, pilih repositori, dan isi *Main file path* dengan `streamlit_app.py`.
3. Deploy, lalu salin URL aplikasi.
