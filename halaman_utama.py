import pandas as pd
import streamlit as st

from utils import muat_semua, URUTAN_SEGMEN

df, model, meta = muat_semua()

st.sidebar.markdown("#### Halaman Utama 🏠")

st.title("🎓 Segmentasi Siswa Berdasarkan Nilai Ujian")
st.write(
    "Aplikasi untuk mengelompokkan siswa berdasarkan capaian nilai matematika, "
    "membaca, dan menulis menggunakan algoritma **K-Means clustering**."
)

st.subheader("Latar Belakang")
st.write(
    "Pembinaan siswa yang seragam sering kurang tepat sasaran karena tingkat kemampuan "
    "siswa berbeda-beda. Dengan mengelompokkan siswa berdasarkan pola nilai ujiannya, "
    "pihak sekolah dapat menyusun program pendampingan yang sesuai untuk tiap kelompok."
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Jumlah Data", f"{len(df):,}")
c2.metric("Algoritma Terpilih", "K-Means")
c3.metric("Jumlah Klaster", meta["k"])
c4.metric("Silhouette Score", f'{meta["metrik"]["kmeans"]["Silhouette (naik lebih baik)"]:.3f}')

st.subheader("Cara Menggunakan Aplikasi")
st.markdown(
    """
1. **EDA**: jelajahi data siswa, distribusi nilai, korelasi, faktor latar belakang, dan hasil klaster.
2. **Prediksi Segmen**: masukkan skor Math, Reading, dan Writing untuk mengetahui segmen siswa.
"""
)

st.subheader("Perbandingan Dua Model")
st.write(
    "Sebelum memilih model untuk diserialisasi, K-Means dibandingkan dengan AGNES "
    "(Agglomerative Hierarchical Clustering, linkage Ward) pada jumlah klaster yang sama."
)
perbandingan = pd.DataFrame({
    "K-Means": meta["metrik"]["kmeans"],
    "AGNES (Ward)": meta["metrik"]["agnes"],
}).round(3)
st.dataframe(perbandingan)
st.caption(
    "K-Means unggul pada ketiga metrik dan memiliki fungsi predict() untuk siswa baru, "
    "sehingga dipilih sebagai model akhir."
)

st.subheader("Profil Segmen")
profil = (pd.DataFrame(meta["profil"]).set_index("segmen")
          .loc[URUTAN_SEGMEN]
          .rename(columns={"math_score": "Math", "reading_score": "Reading",
                           "writing_score": "Writing", "jumlah_siswa": "Jumlah Siswa",
                           "persen": "Persen (%)"}))
st.dataframe(profil)
st.caption(
    "Nama segmen ditentukan dari interpretasi rata-rata skor tiap klaster, "
    "bukan otomatis oleh algoritma."
)
