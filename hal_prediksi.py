import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from utils import (FITUR, NAMA_TAMPIL, REKOMENDASI, URUTAN_SEGMEN, WARNA_SEGMEN,
                   muat_semua, prediksi_segmen)

df, model, meta = muat_semua()

st.sidebar.markdown("#### Halaman Prediksi 🎯")

st.title("Prediksi Segmen Siswa")
st.write(
    "Masukkan skor Math, Reading, dan Writing untuk mengetahui segmen siswa "
    "menurut model K-Means."
)

st.subheader("Input Skor")
col1, col2, col3 = st.columns(3)
with col1:
    math = st.number_input("Math Score", min_value=0, max_value=100,
                           value=70, step=1)
with col2:
    reading = st.number_input("Reading Score", min_value=0, max_value=100,
                              value=70, step=1)
with col3:
    writing = st.number_input("Writing Score", min_value=0, max_value=100,
                              value=70, step=1)

if st.button("Tentukan Segmen", type="primary"):
    # Nama dan urutan kolom harus sama dengan data training
    data_baru = pd.DataFrame([{
        "math_score": math,
        "reading_score": reading,
        "writing_score": writing,
    }])
    segmen = prediksi_segmen(model, meta, data_baru)[0]

    st.subheader("Hasil Segmentasi")
    st.metric("Segmen Siswa", segmen)

    pesan = f"Siswa dengan skor tersebut termasuk dalam segmen **{segmen}**. {REKOMENDASI[segmen]}"
    if segmen == "Kemampuan Tinggi":
        st.success(pesan)
    elif segmen == "Kemampuan Sedang":
        st.info(pesan)
    else:
        st.warning(pesan)

    # Perbandingan skor input dengan rata-rata tiap segmen
    profil = (pd.DataFrame(meta["profil"]).set_index("segmen")
              .loc[URUTAN_SEGMEN, FITUR])
    posisi = np.arange(len(FITUR))
    lebar = 0.25

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, nama in enumerate(URUTAN_SEGMEN):
        ax.bar(posisi + (i - 1) * lebar, profil.loc[nama].values, lebar,
               label=f"Rata-rata {nama}", color=WARNA_SEGMEN[nama], alpha=0.75)
    ax.plot(posisi, [math, reading, writing], color="black", marker="o",
            linewidth=2, label="Skor input")
    ax.set_xticks(posisi)
    ax.set_xticklabels([NAMA_TAMPIL[f] for f in FITUR])
    ax.set_ylim(0, 105)
    ax.set_ylabel("Skor")
    ax.set_title("Skor input dibandingkan rata-rata tiap segmen")
    ax.legend(loc="lower right", fontsize=8)
    st.pyplot(fig)
    plt.close(fig)

    with st.expander("Lihat data yang dikirim ke model"):
        st.dataframe(data_baru)

st.caption(
    "Hasil merupakan pengelompokan berdasarkan pola pada data historis, "
    "bukan penilaian final terhadap kemampuan siswa."
)
